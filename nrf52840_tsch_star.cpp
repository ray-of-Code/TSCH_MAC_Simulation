#include "nrf52840_tsch_star.h"

// ============================================================
// nRF52840 IEEE 802.15.4-2020 TSCH MAC — Star Topology
// nrf52840_tsch_star.cpp — Event-driven implementation
//
// Three OpenMP threads run simultaneously for 120 real seconds:
//
//   Thread 0 — sensor_sampling_loop()
//              Dedicated high-speed BME280 acquisition thread.
//              Runs run_sensor_acquisition() for all 8 sensors
//              in a continuous loop.  After each full round it
//              calls wait_until_us() to enforce the hardware rule:
//                T_sample > T_acq + T_conv  (10,600 µs)
//              This prevents DMA contention on the I2C bus and
//              models the minimum safe inter-measurement interval.
//              Packet generation (DRDY hook) fires inside each
//              run_sensor_acquisition() call.
//
//   Thread 1 — channel_quality_loop()
//              Calls update_channel_quality() every slotframe (90 ms).
//              Uses the Log-Distance Path Loss model [PL] to compute
//              a physically meaningful BER per sensor based on its
//              simulated distance from the coordinator.
//
//   Thread 2 — tsch_slot_loop()
//              Executes every 10 ms TSCH slot.  No longer calls
//              run_sensor_acquisition() — that is now entirely
//              owned by Thread 0.
//
// Packet generation is event-driven [ED]:
//   run_sensor_acquisition() → bme.reading.valid = true
//   → threshold check → packet_generation() or packet_generation_emg()
//   → packet enqueued (protected by nodes_mtx[sid])
//
// Slot execution order per 90 ms slotframe:
//   Slot 0    — execute_eb_slot()   EB broadcast + association
//   Slots 1–8 — execute_rx_slot()   dedicated sensor data delivery
// ============================================================

// ============================================================
// SECTION A: nRF52840 RADIO STATE TRANSITIONS
//
// Two functions model enabling the radio for TX or RX.
// Both return the wall-clock time (µs) when the radio is ready.
//
// nrf_radio_rxen():  write FREQUENCY register (0.016 µs AHB) +
//                    trigger RXEN task + 40 µs fast ramp-up.
//
// nrf_radio_txen():  same channel setup +
//                    EasyDMA loads psdu_bytes from RAM (~4 µs) +
//                    trigger TXEN task + 40 µs fast ramp-up.
//
// Both charge energy during ramp-up at the full RX/TX current
// (PA/LNA are active throughout the 40 µs window).
// ============================================================

// Enable radio for receive on channel new_ch_idx.
// Returns wall-clock time when RXEN→READY is complete.
double nrf_radio_rxen(NRF_RadioDevice& dev, int new_ch_idx, double t_start)
    {
    const int  phy_ch     = channel_index_to_physical(new_ch_idx);
    const bool ch_changed = (dev.current_ch != phy_ch);
    double t = t_start;

    if(ch_changed)
        {
        // Write FREQUENCY register via AHB — negligible overhead
        radio_transition(dev, NRF_RadioState::STANDBY, NRF_CHANNEL_SET_US);
        t += NRF_CHANNEL_SET_US;
        dev.current_ch = phy_ch;
        dma_overhead_us += NRF_CHANNEL_SET_US;
        }

    // Trigger RXEN task — radio ramps up, PLL locks
    radio_transition(dev, NRF_RadioState::RXRU, NRF_RAMPUP_US);
    t += NRF_RAMPUP_US;
    dev.pll_locked     = true;
    dev.state          = NRF_RadioState::RXIDLE;
    dev.rxen_ready_us  = t;
    dev.rssi_valid     = false;
    radio_rampup_count++;
    radio_rampup_energy_J += NRF_E_RADIO_RX * NRF_RAMPUP_US;
    return t;
    }

// Prepare radio for transmit on channel new_ch_idx.
// EasyDMA loads psdu_bytes into the radio TX buffer.
// Returns wall-clock time when TXEN→READY is complete.
double nrf_radio_txen(NRF_RadioDevice& dev, int new_ch_idx, int psdu_bytes, double t_start)
    {
    double t = t_start;
    const int  phy_ch     = channel_index_to_physical(new_ch_idx);
    const bool ch_changed = (dev.current_ch != phy_ch);

    if(ch_changed)
        {
        radio_transition(dev, NRF_RadioState::STANDBY, NRF_CHANNEL_SET_US);
        t += NRF_CHANNEL_SET_US;
        dev.current_ch = phy_ch;
        dma_overhead_us += NRF_CHANNEL_SET_US;
        }

    // EasyDMA: copy psdu_bytes from RAM to radio TX buffer
    const double dma_time = nrf_dma_load_us(psdu_bytes) + NRF_DMA_SETUP_US;
    radio_transition(dev, NRF_RadioState::STANDBY, dma_time);
    t += dma_time;
    dev.tx_buf_bytes = min(psdu_bytes, NRF_TX_BUF_SIZE);
    dma_overhead_us += dma_time;

    if(psdu_bytes > NRF_TX_BUF_SIZE) tx_overflow_count++;

    // Trigger TXEN task — radio ramps up, PLL locks
    radio_transition(dev, NRF_RadioState::TXRU, NRF_RAMPUP_US);
    t += NRF_RAMPUP_US;
    dev.pll_locked = true;
    dev.state      = NRF_RadioState::TX_PREAMBLE;
    radio_rampup_count++;
    radio_rampup_energy_J += NRF_E_RADIO_TX * NRF_RAMPUP_US;
    return t;
    }

// Helper: total TX preparation time (DMA + ramp-up)
inline double nrf_tx_total_prep_us(int psdu)
    { return NRF_DMA_SETUP_US + psdu * NRF_DMA_US_PER_BYTE + NRF_RAMPUP_US; }

// ============================================================
// SECTION B: CHANNEL QUALITY UPDATE  [PL]
//
// update_channel_quality() is called by Thread 0 (channel_quality_loop)
// once every slotframe (90 ms).  It uses sensor_distance_ber(i) which
// applies the Log-Distance Path Loss model:
//
//   BER = f( P_tx − PL(d_i) + fading(1 dB σ) )
//
// Nearer sensors (small d) receive stronger signal → low BER → high LQI.
// Farther sensors (large d) receive weaker signal  → high BER → low LQI.
// A small Gaussian fading term (σ = 1 dB) is applied each call to
// simulate short-term multipath variation without losing the
// distance-dependent trend.
//
// The BER/LQI/RSSI values written here are read by get_lqi() in the
// slot execution functions, creating a closed feedback loop between
// the interference model and the MAC layer behaviour.
// ============================================================

void update_channel_quality()
    {
    lock_guard<mutex> lk(ber_mutex);
    ofstream f("ber_nrf52840_tsch.csv", first_done == 0 ? ios::out : ios::app);

    for(int i = 0; i < number_of_sensors; i++)
        {
        // [PL] Distance-based BER via Log-Distance Path Loss model
        const double ber     = sensor_distance_ber(i);
        sensor_ber[i]        = ber;
        sensor_lqi[i]        = ber_to_lqi(ber);

        const int rssi_dbm   = ber_to_rssi_dbm(ber);
        NRF_RadioDevice& rad = sensor_nodes[i + 1].radio;
        rad.rssi_dbm = static_cast<int8_t>(rssi_dbm);
        rad.rssi_raw = static_cast<uint8_t>(dbm_to_rssi_raw(rssi_dbm));

        f << fixed << setprecision(6) << ber << "\t";
        }
    f << "\n";
    }

// Thread-safe LQI read for sensor sid
inline int get_lqi(int sid)
    { lock_guard<mutex> lk(ber_mutex); return sensor_lqi[sid]; }

// ============================================================
// SECTION B2: BURST CAPACITY CALCULATOR  [BU2]
//
// After the first packet exchange in a slot, returns how many
// additional exchanges fit in the remaining time.
//
// Per-exchange cost (nRF52840):
//   BURST_TURNAROUND_US  = NRF_REG_WRITE_US + NRF_RAMPUP_US (~40 µs)
//   EasyDMA reload       = NRF_DMA_SETUP_US + psdu × NRF_DMA_US_PER_BYTE
//   Frame on air         = bytes_to_us(PHY_SHR + PHY_PHR + psdu)
//   ACK delay            = macTsRxAckDelay_us
//   ACK on air           = PHY_ACK_TX_US
//
// Capped at BURST_MAX_PACKETS − 1 (first packet already sent).
// ============================================================
int compute_burst_capacity(int psdu_bytes, double t_after_ack, double slot_end)
    {
    const double per_exchange = BURST_TURNAROUND_US
                              + nrf_dma_load_us(psdu_bytes)
                              + bytes_to_us(PHY_SHR_BYTES + PHY_PHR_BYTES + psdu_bytes)
                              + macTsRxAckDelay_us
                              + PHY_ACK_TX_US;
    const double available = slot_end - t_after_ack - BURST_GUARD_US;
    if(available <= 0.0) return 0;
    return min(static_cast<int>(available / per_exchange), BURST_MAX_PACKETS - 1);
    }

// ============================================================
// SECTION B3: SCHEDULE LOOKUP  [RA3]
//
// After resource reallocation the link table entries change.
// These helpers always read the live table so callers always
// get the current assignment rather than the original one.
// ============================================================

// Return which sensor_id is assigned to the given slot
int get_sensor_for_slot(int slot)
    {
    for(int i = 0; i < num_links; i++)
        if(tsch_link_table[i].timeslot == static_cast<uint16_t>(slot)
           && tsch_link_table[i].sensor_id >= 0)
            return tsch_link_table[i].sensor_id;
    return slot - SENSOR_SLOT_BASE; // fallback
    }

// Return the channel offset currently assigned to sensor_id
int get_channel_offset_for_sensor(int sensor_id)
    {
    for(int i = 0; i < num_links; i++)
        if(tsch_link_table[i].sensor_id == sensor_id)
            return static_cast<int>(tsch_link_table[i].channel_offset);
    return sensor_id + 1; // fallback
    }

// ============================================================
// Forward declarations — packet_generation functions are defined
// in Section K but called from run_sensor_acquisition (Section C)
// ============================================================
void packet_generation    (int sid, int pgr, int dtr_rate, int ds);
void packet_generation_emg(int sid, int pgr_emg, int dtr_rate, int ds);

// ============================================================
// SECTION B4: EVENT QUEUE MANAGEMENT  [ED1-ED4]
//
// push_event()          — schedule a SENSOR_DRDY event
// process_due_events()  — fire all events whose fire_us ≤ now_us()
//
// Both are called from tsch_slot_loop() (Thread 1) only.
// No mutex needed — the event queue is single-threaded.
//
// NOTE: In this implementation the DRDY handler calls
// packet_generation() / packet_generation_emg() directly
// from run_sensor_acquisition(), so process_due_events() is
// available for any future event types without requiring
// changes to the acquisition pipeline.
// ============================================================

inline void push_event(EventType type, int sensor_id, double fire_us)
    { event_queue.push({ fire_us, type, sensor_id }); }

void process_due_events()
    {
    const double now = now_us();
    while(!event_queue.empty() && event_queue.top().fire_us <= now)
        {
        const SimEvent ev = event_queue.top();
        event_queue.pop();
        events_total++;
        // Currently all events are SENSOR_DRDY.
        // Packet generation is handled directly in run_sensor_acquisition(),
        // so no further action is needed here — the event is just counted.
        if(ev.type == EventType::SENSOR_DRDY) events_sensor_drdy++;
        }
    }

// ============================================================
// SECTION C: BME280 SENSOR ACQUISITION PIPELINE  [ED3]
//
// T_sample = T_acq design:
//   The sensor acquires at the BME280's maximum continuous rate.
//   There is no idle gap between measurements — the next acquisition
//   starts as soon as the previous one is complete.
//
//   T_acq = I2C config (500 µs) + measure (9300 µs) + I2C read (500 µs)
//         = 10,300 µs = 10.3 ms
//
//   This gives ~97 acquisitions per second per sensor.
//   The radio slot fires every 90 ms per sensor (1 per slotframe),
//   so ~9 packets queue up between each delivery opportunity.
//   BUFFER_SIZE = 10 matches this: the queue holds exactly one
//   slotframe worth of readings before drops begin.
//
// DYNAMIC MEASUREMENT TIME (BME280 datasheet §9.1, osrs=1):
//   t = 1.25 + 2.3 + 2.875 + 2.875 = 9.3 ms  (BME280_MEASURE_US)
//   All three channels measured in one unified LOW_POWER interval.
//
// DRDY HOOK [ED3]:
//   After bme.reading.valid = true, threshold check fires immediately:
//   T > 45°C or H > 85% or P out of range → emergency, else normal.
// ============================================================
void run_sensor_acquisition(int node_idx)
    {
    SensorNode&    node = sensor_nodes[node_idx];
    NRF_MCUDevice& mcu  = node.mcu;
    BME280Sensor&  bme  = node.sensors;
    Battery&       bat  = node.battery;

    // Simulate readings: base value shifted per node + small random variation.
    // Node 1 reads ~21.5 °C,  node 8 reads ~32.0 °C (ascending temperature).
    // Node 7 (30 m) will approach the 45 °C threshold when var > +0.5.
    const float T_base = 20.0f + static_cast<float>(node_idx) * 1.5f;
    const float H_base = 45.0f + static_cast<float>(node_idx) * 2.5f;
    const float P_base = 1013.0f - static_cast<float>(node_idx) * 0.3f;
    const float var    = static_cast<float>(rand_double(-0.5, 0.5));

    // ---- Step 1: Write forced-mode config to BME280 via I2C ----
    bme.state_th = SensorState::WARMUP;
    bme.state_p  = SensorState::WARMUP;
    nrf_mcu_transition(mcu, NRF_PowerMode::ACTIVE, BME280_I2C_US);
    bme.energy_J += BME280_E_ACTIVE * BME280_I2C_US;

    // ---- Step 2: Single LOW_POWER interval for all three conversions ----
    // BME280 performs T, P, H sequentially inside the chip.
    // The CPU stays in LOW_POWER the whole time, waking on DRDY.
    // t_measure = 1.25 + 2.3 + 2.875 + 2.875 = 9300 µs  (BME280_MEASURE_US)
    bme.state_th = SensorState::CONVERTING;
    bme.state_p  = SensorState::CONVERTING;
    nrf_mcu_transition(mcu, NRF_PowerMode::LOW_POWER, BME280_MEASURE_US);
    bme.energy_J += BME280_E_ACTIVE * BME280_MEASURE_US;

    // Readings are latched at end of conversion
    bme.reading.temperature_C = T_base + var;
    bme.reading.humidity_pct  = H_base + var * 2.0f;
    bme.reading.pressure_hPa  = P_base + var;

    // ---- Step 3: Burst-read all results via I2C ----
    bme.state_th = SensorState::READY;
    bme.state_p  = SensorState::READY;
    nrf_mcu_transition(mcu, NRF_PowerMode::ACTIVE, BME280_I2C_US);
    bme.energy_J += BME280_E_ACTIVE * BME280_I2C_US;

    // ---- Mark reading valid ----
    bme.reading.valid        = true;
    bme.reading.timestamp_ms = static_cast<uint32_t>(now_us() / 1000.0);
    bme.acq_count++;
    bme.last_acq_us = now_us();
    bme.state_th    = SensorState::SLEEP;
    bme.state_p     = SensorState::SLEEP;

    sensor_acq_total++;
    sensor_acq_energy_J += bme.energy_J;
    bat.drain(bme.energy_J, NRF_VDD_V);
    nrf_mcu_transition(mcu, NRF_PowerMode::SLEEP, 0.0);

    // ---- [ED3] Simulate BME280 DRDY hardware interrupt ----
    //
    // On real hardware: BME280 DRDY pin asserts here.
    //   nRF52840 GPIOTE detects the edge → EGU → CPU interrupt.
    //   ISR reads sensor data (already in bme.reading) and decides
    //   whether the event is routine or an emergency.
    //
    // In simulation: call packet generation directly.
    //   sid = node_idx - 1  (node_idx 1–8 → sensor 0–7)
    //   payload size = PAYLOAD_HEADER_BYTES (20 bytes) — no padding.
    //
    const int sid = node_idx - 1;

    if(bme280_is_emergency(bme.reading))
        {
        // Threshold exceeded — generate an emergency packet (data_type = 0)
        packet_generation_emg(sid, 1, 12500, PAYLOAD_HEADER_BYTES);
        emg_count_p++;
        }
    else
        {
        // Normal reading — generate a routine data packet (data_type = 3)
        packet_generation(sid, 1, 12500, PAYLOAD_HEADER_BYTES);
        count_p++;
        }
    }

// ============================================================
// SECTION D: ENHANCED BEACON CONSTRUCTION
//
// Builds the TschEB struct with TschSlotframeLinkIE carrying
// the current link table.  After resource reallocation [RA4],
// sensors receive updated slot/channel assignments automatically
// in the next EB without any out-of-band signalling.
// ============================================================
TschEB build_tsch_eb(uint64_t asn)
    {
    TschEB eb;
    eb.pan_coord   = true;
    eb.join_metric = MAC_JOIN_METRIC_COORD;
    eb.tx_time_us  = now_us();
    eb.asn_at_tx   = asn;
    eb.seq_num     = static_cast<uint8_t>(sensor_nodes[0].radio.seq_num++ & 0xFF);

    const int idx  = get_tsch_channel(asn, 0);
    eb.phy_channel = channel_index_to_physical(idx);
    eb.freq_reg    = nrf_freq_reg(eb.phy_channel);

    eb.sync_ie   = { asn, MAC_JOIN_METRIC_COORD };
    eb.ts_ie     = { MAC_TSCH_TEMPLATE_ID };
    eb.ch_hop_ie = { 0, 0 };

    eb.sf_link_ie.slotframe_handle = SLOTFRAME_HANDLE;
    eb.sf_link_ie.slotframe_size   = SLOTFRAME_SIZE;
    eb.sf_link_ie.links.push_back(
        { EB_SLOT, 0, LINK_OPT_TX | LINK_OPT_SHARED | LINK_OPT_TIMEKEEPING });

    for(int i = 0; i < num_links; i++)
        { const auto& lk = tsch_link_table[i];
          if(lk.sensor_id >= 0)
              eb.sf_link_ie.links.push_back({ lk.timeslot, lk.channel_offset, LINK_OPT_TX }); }

    eb.sf_link_ie.num_links = static_cast<uint8_t>(eb.sf_link_ie.links.size());
    return eb;
    }

// ============================================================
// SECTION E: ASN SYNCHRONISATION AND EB PROCESSING
// ============================================================

// Increment the global ASN at the start of each slot
void advance_asn()
    { lock_guard<mutex> lk(asn_mutex); global_asn++; check_set++; }

// Process a received EB: update sync state, trigger association
void process_eb(int sid, const TschEB& eb)
    {
    TschSyncState& ss = tsch_sync[sid];

    if(eb.sync_ie.asn >= ss.local_asn)
        {
        ss.local_asn     = eb.sync_ie.asn;
        ss.last_sync_us  = eb.tx_time_us;
        ss.lost_eb_count = 0;
        ss.synced        = true;
        ss.join_metric   = MAC_JOIN_METRIC_SENSOR;

        lock_guard<mutex> alk(assoc_mutex);
        assoc_rec[sid].on_eb_received(); // SCANNING → JOINING

        // Do NOT associate here directly.  The sensor must compete via
        // CSMA-CA in slot 0 (execute_eb_slot contention phase) to send
        // an Association Request and receive a Response.  That is what
        // produces realistic collisions when all 8 sensors contend
        // simultaneously on the first EB.  [AS2][CS2][CS3]
        }
    else
        {
        ss.lost_eb_count++;
        if(ss.lost_eb_count >= aMaxLostBeacons)
            {
            ss.synced = false;
            lock_guard<mutex> alk(assoc_mutex);
            if(assoc_rec[sid].is_associated())
                {
                assoc_rec[sid].on_beacon_loss();
                assoc_rec[sid].disassoc_time_us = now_us();
                disassoc_involuntary++;
                cout << "[DISASSOC] Sensor " << sid
                     << " disassociated (beacon loss) at t="
                     << static_cast<int>(now_us() / 1000.0) << " ms\n";
                }
            }
        }

    // Update neighbour table entry for the coordinator (address 0)
    bool found = false;
    for(auto& ne : neighbor_table[sid])
        if(ne.short_addr == 0)
            { ne.last_seen_asn = eb.asn_at_tx; ne.join_metric = 0;
              ne.is_time_source = true; ne.num_rx++; found = true; break; }
    if(!found)
        neighbor_table[sid].push_back({ 0, true, 0, -128, eb.asn_at_tx, 1, 0 });
    }

// ============================================================
// SECTION F: COORDINATOR CSMA-CA FOR SLOT 0 (EB TRANSMISSION)
//
// Called once per CCA step while the coordinator waits to
// transmit its Enhanced Beacon.
// Returns:
//   +1  CW = 0  → clear to transmit
//    0  CW > 0  → need one more CCA
//   -1  time expired → abort
// ============================================================
int run_eb_cca(double slot_end_us)
    {
    if(now_us() >= slot_end_us - 3.0 * aUnitBackoffPeriod_us) return -1;

    const double time_in_rx = now_us() - sensor_nodes[0].radio.rxen_ready_us;
    if(time_in_rx < NRF_CCA_DURATION_US)
        {
        cca_miss_count++;
        wait_until_us(sensor_nodes[0].radio.rxen_ready_us + NRF_CCA_DURATION_US);
        sensor_nodes[0].radio.rssi_valid = true;
        }

    csma_eb.CW--;
    return (csma_eb.CW == 0) ? +1 : 0;
    }

// ============================================================
// SECTION G2: PER-SENSOR CCA FOR ASSOCIATION IN SLOT 0  [CS2]
//
// Runs one CSMA-CA step for sensor sid.
// Returns:
//   +1  CW = 0  → sensor may transmit Association Request
//    0  CW > 0  → backoff again
//   -1  NB > MAC_MAX_CSMA_BACKOFFS or time expired → give up
// ============================================================
int run_sensor_cca(int sid, double slot_end_us)
    {
    CsmaCaState& cs = csma_sensor[sid];

    const double time_needed = ASSOC_REQ_TX_US + macTsRxAckDelay_us
                             + PHY_ACK_TX_US + ASSOC_RESP_TX_US + 500.0;
    if(now_us() >= slot_end_us - time_needed) return -1;

    // Enforce RSSI settling (15 µs) before reading CCA
    SensorNode& sn = sensor_nodes[sid + 1];
    const double time_in_rx = now_us() - sn.radio.rxen_ready_us;
    if(time_in_rx < NRF_CCA_DURATION_US)
        {
        cca_miss_count++;
        wait_until_us(sn.radio.rxen_ready_us + NRF_CCA_DURATION_US);
        sn.radio.rssi_valid = true;
        }

    const int  lqi           = get_lqi(sid);
    const bool channel_clear = lqi_acceptable(lqi, 3);

    if(channel_clear)
        { cs.CW--; return (cs.CW == 0) ? +1 : 0; }
    else
        {
        cs.CW = 2; cs.NB++; cs.BE = min(cs.BE + 1, MAC_MAX_BE);
        if(cs.NB > MAC_MAX_CSMA_BACKOFFS) { cs.reset(); return -1; }
        return 0;
        }
    }

// ============================================================
// SECTION G3: ASSOCIATION REQUEST/RESPONSE EXCHANGE  [AS2][AS3]
//
// After winning the CSMA-CA contention, the sensor transmits
// a 10-byte Association Request (AR bit set — ACK expected).
// The coordinator receives, sends ACK, then sends a 16-byte
// Association Response assigning short_addr = sid + 1.
// The sensor ACKs the response and moves to ASSOCIATED.
//
// Returns true on success, false if time or LQI check fails.
// ============================================================
bool transmit_assoc_request(int sid, int ch_idx, double slot_end_us)
    {
    SensorNode& sn    = sensor_nodes[sid + 1];
    SensorNode& coord = sensor_nodes[0];

    const double time_needed = ASSOC_REQ_TX_US + macTsRxAckDelay_us
                             + PHY_ACK_TX_US + ASSOC_RESP_TX_US
                             + PHY_ACK_TX_US + 300.0;
    if(now_us() >= slot_end_us - time_needed) return false;

    const int lqi = get_lqi(sid);
    if(!lqi_acceptable(lqi, 3))
        { lock_guard<mutex> alk(assoc_mutex);
          assoc_fail_lqi_total++; csma_sensor[sid].reset(); return false; }

    // ---- Sensor: encode payload + EasyDMA load + TXEN ----
    nrf_mcu_transition(sn.mcu, NRF_PowerMode::ACTIVE, NRF_ENCODE_US);
    const double tx_prep  = nrf_tx_total_prep_us(ASSOC_REQ_PSDU);
    const double tx_start = now_us() + tx_prep;
    nrf_radio_txen(sn.radio, ch_idx, ASSOC_REQ_PSDU, now_us());
    sn.radio.seq_num++;

    // ---- Sensor transmits Association Request ----
    wait_until_us(tx_start);
    radio_transition(sn.radio, NRF_RadioState::TX_PREAMBLE, bytes_to_us(PHY_SHR_BYTES));
    radio_transition(sn.radio, NRF_RadioState::TX_FRAME,
                     bytes_to_us(PHY_PHR_BYTES + ASSOC_REQ_PSDU));
    const double req_end = tx_start + ASSOC_REQ_TX_US;
    wait_until_us(req_end);
    sn.radio.state = NRF_RadioState::STANDBY;
    nrf_mcu_transition(sn.mcu, NRF_PowerMode::LOW_POWER, ASSOC_REQ_TX_US);

    // ---- Coordinator receives via EasyDMA ----
    radio_transition(coord.radio, NRF_RadioState::RX, ASSOC_REQ_TX_US);
    const double dma_r = nrf_dma_read_us(ASSOC_REQ_PSDU);
    nrf_mcu_transition(coord.mcu, NRF_PowerMode::ACTIVE, dma_r + NRF_REG_WRITE_US);
    dma_overhead_us += dma_r + NRF_REG_WRITE_US;

    // ---- Coordinator sends ACK (hardware auto-ACK) ----
    const double ack1_start = req_end + macTsRxAckDelay_us;
    wait_until_us(ack1_start);
    radio_transition(coord.radio, NRF_RadioState::STANDBY, macTsRxAckDelay_us);
    radio_transition(coord.radio, NRF_RadioState::TX_ACK,  PHY_ACK_TX_US);
    coord.radio.state = NRF_RadioState::STANDBY;
    dma_overhead_us += NRF_REG_WRITE_US;
    nrf_mcu_transition(coord.mcu, NRF_PowerMode::LOW_POWER, PHY_ACK_TX_US);

    // ---- Sensor receives ACK ----
    radio_transition(sn.radio, NRF_RadioState::STANDBY, macTsTxAckDelay_us);
    radio_transition(sn.radio, NRF_RadioState::RXIDLE,  macTsAckWait_us);
    radio_transition(sn.radio, NRF_RadioState::RX,      PHY_ACK_TX_US);
    sn.radio.state = NRF_RadioState::STANDBY;
    nrf_mcu_transition(sn.mcu, NRF_PowerMode::ACTIVE, NRF_DMA_US_PER_BYTE);
    const double ack1_end = ack1_start + PHY_ACK_TX_US;
    wait_until_us(ack1_end);

    // ---- Coordinator builds and sends Association Response ----
    nrf_mcu_transition(coord.mcu, NRF_PowerMode::ACTIVE, NRF_ENCODE_US);
    const double resp_start = ack1_end + macTsTxAckDelay_us;
    nrf_radio_txen(coord.radio, ch_idx, ASSOC_RESP_PSDU, ack1_end);
    wait_until_us(resp_start);
    radio_transition(coord.radio, NRF_RadioState::TX_PREAMBLE, bytes_to_us(PHY_SHR_BYTES));
    radio_transition(coord.radio, NRF_RadioState::TX_FRAME,
                     bytes_to_us(PHY_PHR_BYTES + ASSOC_RESP_PSDU));
    const double resp_end = resp_start + ASSOC_RESP_TX_US;
    wait_until_us(resp_end);
    coord.radio.state = NRF_RadioState::STANDBY;
    nrf_mcu_transition(coord.mcu, NRF_PowerMode::LOW_POWER, ASSOC_RESP_TX_US);

    // ---- Sensor receives Association Response ----
    nrf_radio_rxen(sn.radio, ch_idx, ack1_end);
    radio_transition(sn.radio, NRF_RadioState::RXIDLE, macTsRxWait_us);
    radio_transition(sn.radio, NRF_RadioState::RX,     ASSOC_RESP_TX_US);
    const double dma_resp = nrf_dma_read_us(ASSOC_RESP_PSDU);
    radio_transition(sn.radio, NRF_RadioState::STANDBY, dma_resp);
    dma_overhead_us += dma_resp;
    sn.radio.state = NRF_RadioState::STANDBY;
    nrf_mcu_transition(sn.mcu, NRF_PowerMode::ACTIVE, 200.0);

    // ---- Sensor sends ACK for Association Response ----
    const double ack2_start = resp_end + macTsRxAckDelay_us;
    wait_until_us(ack2_start);
    radio_transition(sn.radio,    NRF_RadioState::TX_ACK, PHY_ACK_TX_US);
    radio_transition(coord.radio, NRF_RadioState::RXIDLE, macTsAckWait_us);
    radio_transition(coord.radio, NRF_RadioState::RX,     PHY_ACK_TX_US);
    sn.radio.state    = NRF_RadioState::STANDBY;
    coord.radio.state = NRF_RadioState::STANDBY;
    const double ack2_end = ack2_start + PHY_ACK_TX_US;
    wait_until_us(ack2_end);

    // ---- Sensor transitions to ASSOCIATED [AS3] ----
    { lock_guard<mutex> alk(assoc_mutex);
      assoc_rec[sid].on_assoc_response(static_cast<uint16_t>(sid + 1));
      assoc_rec[sid].assoc_time_us = now_us();
      assoc_rec[sid].state         = AssocState::ASSOCIATED;
      assoc_req_sent_total++;
      assoc_resp_recv_total++; }

    tsch_sync[sid].synced       = true;
    tsch_sync[sid].lost_eb_count = 0;

    for(auto& ne : neighbor_table[sid])
        if(ne.short_addr == 0)
            { ne.link_quality = lqi; ne.rssi_dbm = sn.radio.rssi_dbm; break; }

    cap_packet++;
    cout << "[ASSOC] Sensor " << sid << " ASSOCIATED"
         << " (addr=0x" << hex << assoc_rec[sid].short_addr << dec
         << ", LQI=" << lqi
         << ", t=" << static_cast<int>(now_us() / 1000.0) << " ms)\n";

    sn.battery.drain(sn.mcu.energy_J,       NRF_VDD_V);
    sn.battery.drain(sn.radio.energy_J,     NRF_VDD_V);
    coord.battery.drain(coord.mcu.energy_J,   NRF_VDD_V);
    coord.battery.drain(coord.radio.energy_J, NRF_VDD_V);
    csma_sensor[sid].reset();
    return true;
    }

// ============================================================
// SECTION G: SLOT 0 — ENHANCED BEACON + ASSOCIATION PHASE
//            [AS1][AS2][AS3][CS2][CS3]
//
// Runs once per slotframe.  The coordinator broadcasts an EB
// every MAC_EB_PERIOD slotframes; on non-EB slotframes all
// nodes sleep the entire slot.
//
// Slot 0 timeline (10 ms total):
//   t=0        Coordinator wakes (RTC interrupt, 4 µs)
//   t=4        Coordinator: slot setup (10 µs) + RXEN (40 µs ramp-up)
//   t=1800     macTsCCAOffset: coordinator starts CSMA-CA
//   t=2120     macTsTxOffset: EB on air (62 bytes = 1984 µs)
//   t≈4104     EB ends → coordinator enables RX for assoc requests
//              Each JOINING/REQUESTING sensor contends:
//                RXEN (40 µs) + CCA (128 µs) + backoff
//                → transmit Association Request if CW=0
//                → coordinator sends ACK + Association Response
//              Collision [CS3]: sensors in same 320 µs window →
//                both back off (NB++, BE++), retry next slot 0
//   t≈9600     All sensors → SLEEP mode
//   t=10000    Slot ends
// ============================================================
void execute_eb_slot(uint64_t asn, double slot_start)
    {
    const double slot_end  = slot_start + macTsTimeslotLength_us;
    const int    ch_idx    = get_tsch_channel(asn, 0);
    const bool   should_tx = ((asn / SLOTFRAME_SIZE) % MAC_EB_PERIOD == 0);
    SensorNode&  coord     = sensor_nodes[0];

    const double t_wake = nrf_mcu_wakeup(coord.mcu, slot_start);
    coord.battery.drain(coord.mcu.energy_J, NRF_VDD_V);

    if(should_tx)
        {
        // ---- Coordinator: RXEN + CCA warmup before EB TX ----
        nrf_mcu_transition(coord.mcu, NRF_PowerMode::ACTIVE, NRF_SLOT_SETUP_US);
        const double rx_ready = nrf_radio_rxen(coord.radio, ch_idx, slot_start);
        wait_until_us(rx_ready);
        const double cca_ready = rx_ready + NRF_CCA_DURATION_US;
        wait_until_us(cca_ready);
        coord.radio.rssi_valid = true;
        nrf_mcu_transition(coord.mcu, NRF_PowerMode::LOW_POWER, cca_ready - t_wake);

        // ---- Coordinator CSMA-CA loop for EB transmission ----
        csma_eb.reset();
        double wait_t  = slot_start + macTsCCAOffset_us;
        bool   eb_sent = false;
        double eb_end  = 0.0;

        while(!eb_sent)
            {
            wait_until_us(wait_t);
            if(now_us() >= slot_end - bytes_to_us(EB_SIZE_BYTES) - 300.0) break;

            const int cca = run_eb_cca(slot_end);

            if(cca == +1)
                {
                // ---- CW = 0: coordinator is clear to transmit EB ----
                nrf_mcu_transition(coord.mcu, NRF_PowerMode::ACTIVE, NRF_ENCODE_US);
                const int eb_psdu = EB_SIZE_BYTES - PHY_SHR_BYTES - PHY_PHR_BYTES;
                nrf_radio_txen(coord.radio, ch_idx, eb_psdu,
                    slot_start + macTsTxOffset_us - nrf_tx_total_prep_us(eb_psdu));
                wait_until_us(slot_start + macTsTxOffset_us);

                TschEB eb = build_tsch_eb(asn);
                { lock_guard<mutex> lk(eb_mutex); last_eb = eb; }

                const double eb_tx = bytes_to_us(EB_SIZE_BYTES);
                radio_transition(coord.radio, NRF_RadioState::TX_PREAMBLE,
                                 bytes_to_us(PHY_SHR_BYTES));
                radio_transition(coord.radio, NRF_RadioState::TX_FRAME,
                                 bytes_to_us(eb_psdu));
                coord.radio.state = NRF_RadioState::STANDBY;
                nrf_mcu_transition(coord.mcu, NRF_PowerMode::LOW_POWER, eb_tx);
                eb_end = slot_start + macTsTxOffset_us + eb_tx;
                wait_until_us(eb_end);

                // ---- All sensors attempt to receive the EB ----
                for(int i = 0; i < number_of_sensors; i++)
                    {
                    SensorNode& sn = sensor_nodes[i + 1];
                    const int lqi  = get_lqi(i);

                    nrf_mcu_wakeup(sn.mcu, slot_start);
                    nrf_mcu_transition(sn.mcu, NRF_PowerMode::ACTIVE, NRF_SLOT_SETUP_US);
                    nrf_radio_rxen(sn.radio, ch_idx, slot_start + macTsRxOffset_us);
                    sn.radio.rssi_raw = static_cast<uint8_t>(
                        dbm_to_rssi_raw(ber_to_rssi_dbm(sensor_ber[i])));
                    nrf_mcu_transition(sn.mcu, NRF_PowerMode::LOW_POWER, macTsRxWait_us);

                    if(lqi >= LQI_THRESH)
                        {
                        process_eb(i, eb);
                        if(sn.radio.rx_buf_bytes + EB_SIZE_BYTES <= NRF_RX_BUF_SIZE)
                            {
                            sn.radio.rx_buf_bytes += EB_SIZE_BYTES;
                            const double dma_r = nrf_dma_read_us(eb_psdu);
                            radio_transition(sn.radio, NRF_RadioState::RXIDLE, macTsRxWait_us);
                            radio_transition(sn.radio, NRF_RadioState::RX,     eb_tx);
                            radio_transition(sn.radio, NRF_RadioState::STANDBY, dma_r);
                            dma_overhead_us += dma_r;
                            sn.radio.rx_buf_bytes = 0;
                            nrf_mcu_transition(sn.mcu, NRF_PowerMode::ACTIVE, 100.0);
                            }
                        else
                            { rx_overflow_count++; tsch_sync[i].lost_eb_count++; }

                        for(auto& ne : neighbor_table[i])
                            if(ne.short_addr == 0)
                                { ne.link_quality = lqi;
                                  ne.rssi_dbm = sn.radio.rssi_dbm; break; }
                        }
                    else
                        {
                        tsch_sync[i].lost_eb_count++;
                        if(tsch_sync[i].lost_eb_count >= aMaxLostBeacons)
                            {
                            lock_guard<mutex> alk(assoc_mutex);
                            if(assoc_rec[i].is_associated())
                                {
                                assoc_rec[i].on_beacon_loss();
                                assoc_rec[i].disassoc_time_us = now_us();
                                disassoc_involuntary++;
                                cout << "[DISASSOC] Sensor " << i
                                     << " involuntary disassoc (beacon loss)\n";
                                }
                            }
                        }
                    } // end for each sensor

                eb_sent = true;

                // ---- Association contention phase [CS2][CS3] ----
                // Coordinator enables RX; JOINING sensors contend.
                const double coord_rx_ready =
                    nrf_radio_rxen(coord.radio, ch_idx, eb_end);
                wait_until_us(coord_rx_ready + NRF_CCA_DURATION_US);
                coord.radio.rssi_valid = true;
                nrf_mcu_transition(coord.mcu, NRF_PowerMode::ACTIVE, NRF_SLOT_SETUP_US);

                // Compute initial backoff for each sensor that needs association
                vector<double> sensor_backoff_t(number_of_sensors, 1e18);
                vector<bool>   sensor_needs_assoc(number_of_sensors, false);

                for(int i = 0; i < number_of_sensors; i++)
                    {
                    lock_guard<mutex> alk(assoc_mutex);
                    if(!assoc_rec[i].needs_assoc()) continue;
                    sensor_needs_assoc[i] = true;
                    csma_sensor[i].reset();
                    const double backoff = csma_sensor[i].backoff_us(
                        random_be((1 << csma_sensor[i].BE) - 1));
                    sensor_backoff_t[i] = eb_end + NRF_RAMPUP_US
                                        + NRF_CCA_DURATION_US + backoff;
                    nrf_radio_rxen(sensor_nodes[i+1].radio, ch_idx, eb_end);
                    nrf_mcu_transition(sensor_nodes[i+1].mcu,
                                       NRF_PowerMode::ACTIVE, NRF_SLOT_SETUP_US);
                    }

                // Process backoff expirations window by window
                bool any_pending = true;
                while(any_pending)
                    {
                    any_pending = false;

                    double min_t = slot_end;
                    for(int i = 0; i < number_of_sensors; i++)
                        if(sensor_needs_assoc[i] && sensor_backoff_t[i] < min_t)
                            min_t = sensor_backoff_t[i];

                    if(min_t >= slot_end - 2000.0) break;

                    // Sensors whose backoff fires in the same 320 µs window
                    vector<int> colliders;
                    for(int i = 0; i < number_of_sensors; i++)
                        if(sensor_needs_assoc[i] &&
                           sensor_backoff_t[i] <= min_t + aUnitBackoffPeriod_us)
                            colliders.push_back(i);

                    wait_until_us(min_t);

                    if(colliders.size() > 1)
                        {
                        // [CS3] Collision: all fire simultaneously
                        for(int ci : colliders)
                            {
                            SensorNode&  sni = sensor_nodes[ci + 1];
                            CsmaCaState& cs  = csma_sensor[ci];
                            cs.CW = 2; cs.NB++; cs.BE = min(cs.BE+1, MAC_MAX_BE);

                            // Wasted preamble energy
                            radio_transition(sni.radio, NRF_RadioState::TX_PREAMBLE,
                                             bytes_to_us(PHY_SHR_BYTES));
                            sni.radio.state = NRF_RadioState::STANDBY;
                            nrf_mcu_transition(sni.mcu, NRF_PowerMode::ACTIVE, 100.0);
                            assoc_collision_total++;

                            lock_guard<mutex> alk(assoc_mutex);
                            assoc_rec[ci].req_attempts++;

                            if(cs.NB > MAC_MAX_CSMA_BACKOFFS)
                                { sensor_needs_assoc[ci] = false; cs.reset(); }
                            else
                                {
                                // Standard-compliant: Independent random draw using sensor index (ci) as a seed modifier
                                static thread_local std::mt19937 rng(ci + static_cast<unsigned>(now_us()));
                                std::uniform_int_distribution<int> dist(0, (1 << cs.BE) - 1);
                                
                                const double bo = cs.backoff_us(dist(rng));
                                sensor_backoff_t[ci] = now_us() + bo; 
                                any_pending = true;
                                }
                            }
                        }
                    else if(colliders.size() == 1)
                        {
                        const int wi = colliders[0];
                        CsmaCaState& cs = csma_sensor[wi];
                        const int cca_result = run_sensor_cca(wi, slot_end);

                        if(cca_result == +1)
                            {
                            { lock_guard<mutex> alk(assoc_mutex);
                              assoc_rec[wi].state = AssocState::REQUESTING;
                              assoc_rec[wi].req_attempts++; }

                            const bool ok = transmit_assoc_request(wi, ch_idx, slot_end);
                            sensor_needs_assoc[wi] = false;
                            if(!ok) cs.reset();
                            else
                                {
                                const double t_now = now_us();
                                if(t_now < slot_end - 1000.0)
                                    {
                                    nrf_radio_rxen(coord.radio, ch_idx, t_now);
                                    wait_until_us(t_now + NRF_CCA_DURATION_US);
                                    coord.radio.rssi_valid = true;
                                    }
                                }
                            }
                        else if(cca_result == 0)
                            {
                            // Standard-compliant: Independent random draw using sensor index (wi) as a seed modifier
                            static thread_local std::mt19937 rng(wi + static_cast<unsigned>(now_us()));
                            std::uniform_int_distribution<int> dist(0, (1 << cs.BE) - 1);

                            const double bo = cs.backoff_us(dist(rng));
                            sensor_backoff_t[wi] = now_us() + bo; 
                            any_pending = true;
                            }
                        else
                            { sensor_needs_assoc[wi] = false; cs.reset(); }
                        }

                    for(int i = 0; i < number_of_sensors; i++)
                        if(sensor_needs_assoc[i]) { any_pending = true; break; }

                    if(now_us() >= slot_end - 1000.0) break;
                    } // end association contention loop

                } // end if(cca == +1)
            else if(cca < 0)
                { for(int i = 0; i < number_of_sensors; i++)
                      tsch_sync[i].lost_eb_count++;
                  break; }
            else
                {
                nrf_mcu_transition(coord.mcu, NRF_PowerMode::LOW_POWER,
                                   aUnitBackoffPeriod_us);
                wait_t = now_us() + ((csma_eb.CW == 1)
                    ? aUnitBackoffPeriod_us
                    : csma_eb.backoff_us(random_be((1 << csma_eb.BE) - 1)));
                }
            } // end CSMA-CA while loop

        // Return all sensors to SLEEP mode
        for(int i = 0; i < number_of_sensors; i++)
            {
            SensorNode& sni = sensor_nodes[i + 1];
            nrf_mcu_transition(sni.mcu, NRF_PowerMode::SLEEP, slot_end - now_us());
            sni.battery.drain(sni.mcu.energy_J,   NRF_VDD_V);
            sni.battery.drain(sni.radio.energy_J, NRF_VDD_V);
            }
        }
    else
        {
        // Non-EB slotframe: all nodes sleep the entire slot
        for(int i = 0; i <= number_of_sensors; i++)
            {
            SensorNode& sni = sensor_nodes[i];
            nrf_mcu_transition(sni.mcu, NRF_PowerMode::SLEEP, macTsTimeslotLength_us);
            radio_transition(sni.radio, NRF_RadioState::DISABLED, macTsTimeslotLength_us);
            sni.battery.drain(sni.mcu.energy_J + sni.radio.energy_J, NRF_VDD_V);
            }
        }

    // Coordinator returns to SLEEP mode
    nrf_mcu_transition(coord.mcu, NRF_PowerMode::SLEEP, slot_end - now_us());
    coord.battery.drain(coord.mcu.energy_J,   NRF_VDD_V);
    coord.battery.drain(coord.radio.energy_J, NRF_VDD_V);
    wait_until_us(slot_end);
    }

// ============================================================
// SECTION H: DEDICATED DATA SLOT  [AS1][AS4][BU1-BU4]
//
// Runs for each of slots 1–8 (one per sensor per slotframe).
//
// [AS1] Association guard: only ASSOCIATED sensors transmit.
//       If not associated, both nodes sleep the entire slot.
//
// [AS4] Voluntary disassociation: if battery SOC < 5%, the
//       sensor sends a Disassociation Notification and exits.
//
// Normal data exchange (P1 + ACK1):
//   Coordinator: RXEN → RXIDLE → RX (receives frame) → TX_ACK
//   Sensor:      TXEN → TX_PREAMBLE → TX_FRAME → receive ACK
//
// Burst loop [BU1-BU4]:
//   After P1 delivery, if time remains and queue is non-empty,
//   the sensor reloads EasyDMA and sends P2, P3, P4 on the
//   same channel.  The coordinator stays in RX (FP=1 in P1).
//   Hard cap: BURST_MAX_PACKETS total per slot.
// ============================================================
void execute_rx_slot(int sensor_id, uint64_t asn, double slot_start)
    {
    const double slot_end = slot_start + macTsTimeslotLength_us;
    const int    ch_off   = get_channel_offset_for_sensor(sensor_id);
    const int    ch_idx   = get_tsch_channel(asn, ch_off);
    SensorNode& sn    = sensor_nodes[sensor_id + 1];
    SensorNode& coord = sensor_nodes[0];

    // ---- [AS1] Association guard ----
    { lock_guard<mutex> alk(assoc_mutex);
      if(!assoc_rec[sensor_id].is_associated())
          {
          nrf_mcu_transition(sn.mcu,    NRF_PowerMode::SLEEP, slot_end - now_us());
          nrf_mcu_transition(coord.mcu, NRF_PowerMode::SLEEP, slot_end - now_us());
          radio_transition(sn.radio,    NRF_RadioState::DISABLED, slot_end - now_us());
          radio_transition(coord.radio, NRF_RadioState::DISABLED, slot_end - now_us());
          sn.battery.drain(sn.mcu.energy_J    + sn.radio.energy_J,    NRF_VDD_V);
          coord.battery.drain(coord.mcu.energy_J + coord.radio.energy_J, NRF_VDD_V);
          wait_until_us(slot_end);
          return;
          } }

    // ---- [AS4] Voluntary disassociation when battery is critically low ----
    if(sn.battery.soc_pct() < 5.0)
        { lock_guard<mutex> alk(assoc_mutex);
          if(assoc_rec[sensor_id].is_associated() && !assoc_rec[sensor_id].disassoc_sent)
              {
              nrf_mcu_wakeup(sn.mcu, slot_start);
              nrf_mcu_transition(sn.mcu, NRF_PowerMode::ACTIVE, NRF_ENCODE_US);
              nrf_radio_txen(sn.radio, ch_idx, DISASSOC_PSDU, now_us());
              radio_transition(sn.radio, NRF_RadioState::TX_PREAMBLE,
                               bytes_to_us(PHY_SHR_BYTES));
              radio_transition(sn.radio, NRF_RadioState::TX_FRAME,
                               bytes_to_us(PHY_PHR_BYTES + DISASSOC_PSDU));
              sn.radio.state = NRF_RadioState::STANDBY;
              assoc_rec[sensor_id].on_disassoc_sent();
              assoc_rec[sensor_id].disassoc_time_us = now_us();
              disassoc_voluntary++;
              cout << "[DISASSOC] Sensor " << sensor_id
                   << " voluntary (SOC=" << fixed << setprecision(1)
                   << sn.battery.soc_pct() << "%)\n";
              nrf_mcu_transition(sn.mcu, NRF_PowerMode::SLEEP, slot_end - now_us());
              sn.battery.drain(sn.mcu.energy_J,   NRF_VDD_V);
              sn.battery.drain(sn.radio.energy_J, NRF_VDD_V);
              wait_until_us(slot_end);
              return;
              } }

    // ---- Coordinator: wake + RXEN ----
    nrf_mcu_wakeup(coord.mcu, slot_start);
    nrf_mcu_transition(coord.mcu, NRF_PowerMode::ACTIVE, NRF_SLOT_SETUP_US);
    const double coord_rx_ready = nrf_radio_rxen(coord.radio, ch_idx, slot_start);
    wait_until_us(coord_rx_ready + NRF_CCA_DURATION_US);
    coord.radio.rssi_valid = true;
    nrf_mcu_transition(coord.mcu, NRF_PowerMode::LOW_POWER,
                       macTsRxOffset_us - (coord_rx_ready + NRF_CCA_DURATION_US - slot_start));
    wait_until_us(slot_start + macTsRxOffset_us);
    radio_transition(coord.radio, NRF_RadioState::RXIDLE, macTsRxWait_us);

    const int lqi_val = get_lqi(sensor_id);
    cui_lqi_sum += lqi_val / static_cast<double>(LQI_MAX);
    cui_count++;
    slot_total++;

    // ---- Sensor: wake + check queues ----
    nrf_mcu_wakeup(sn.mcu, slot_start);
    nrf_mcu_transition(sn.mcu, NRF_PowerMode::ACTIVE, NRF_SLOT_SETUP_US);
    lock_guard<mutex> lk(nodes_mtx[sensor_id]);

    // Drop expired packets (older than PACKET_LIFETIME_US)
    while(!nodes_emg[sensor_id].empty() &&
          now_us() - emg_delay_time[sensor_id][0] > PACKET_LIFETIME_US)
        { packet_drop_emg++;
          nodes_emg[sensor_id].erase(nodes_emg[sensor_id].begin());
          emg_delay_time[sensor_id].erase(emg_delay_time[sensor_id].begin()); }
    while(!nodes[sensor_id].empty() &&
          now_us() - delay_time[sensor_id][0] > PACKET_LIFETIME_US)
        { packet_drop++;
          nodes[sensor_id].erase(nodes[sensor_id].begin());
          delay_time[sensor_id].erase(delay_time[sensor_id].begin()); }

    const bool has_normal = !nodes[sensor_id].empty();
    const bool has_emg    = !nodes_emg[sensor_id].empty();

    if(!has_normal && !has_emg)
        {
        nrf_mcu_transition(sn.mcu,    NRF_PowerMode::SLEEP, slot_end - now_us());
        nrf_mcu_transition(coord.mcu, NRF_PowerMode::SLEEP, slot_end - now_us());
        radio_transition(sn.radio,    NRF_RadioState::DISABLED, slot_end - now_us());
        radio_transition(coord.radio, NRF_RadioState::DISABLED, slot_end - now_us());
        sn.battery.drain(sn.mcu.energy_J    + sn.radio.energy_J,    NRF_VDD_V);
        coord.battery.drain(coord.mcu.energy_J + coord.radio.energy_J, NRF_VDD_V);
        wait_until_us(slot_end);
        return;
        }

    // Select packet: emergency first (oldest), then normal
    const bool   send_emg  = (!has_normal) ||
        (has_emg && emg_delay_time[sensor_id][0] <= delay_time[sensor_id][0]);
    const double enqueue_t = send_emg ? emg_delay_time[sensor_id][0]
                                      : delay_time[sensor_id][0];
    const double latency   = now_us() - enqueue_t;
    const int    dt        = send_emg ? nodes_emg[sensor_id][0].data_type
                                      : nodes[sensor_id][0].data_type;

    int payload_bytes = send_emg ? nodes_emg[sensor_id][0].data_size
                                 : nodes[sensor_id][0].data_size;
    payload_bytes = min(payload_bytes, PHY_MAX_PAYLOAD);
    const int    psdu_bytes = payload_bytes + PHY_FCS_BYTES;
    const double data_tx    = bytes_to_us(PHY_SHR_BYTES + PHY_PHR_BYTES + psdu_bytes);

    // Guard: full exchange must fit in the remaining slot
    const double full_exc = macTsTxOffset_us + data_tx + macTsRxAckDelay_us + PHY_ACK_TX_US;
    if(psdu_bytes > NRF_TX_BUF_SIZE || slot_start + full_exc >= slot_end - 200.0)
        {
        if(psdu_bytes > NRF_TX_BUF_SIZE) tx_overflow_count++;
        nrf_mcu_transition(sn.mcu,    NRF_PowerMode::SLEEP, slot_end - now_us());
        nrf_mcu_transition(coord.mcu, NRF_PowerMode::SLEEP, slot_end - now_us());
        wait_until_us(slot_end);
        return;
        }

    { lock_guard<mutex> rlk(realloc_mutex);
      ra_stats[sensor_id].attempts[ch_off % HOPPING_SEQ_LEN]++; }

    // Check channel quality — retry or drop if too poor
    if(!lqi_acceptable(lqi_val, has_emg ? 0 : 3))
        {
        auto& nd = send_emg ? nodes_emg[sensor_id][0] : nodes[sensor_id][0];
        nd.no_trans++;
        if(nd.no_trans > MAC_MAX_FRAME_RETRIES)
            {
            if(send_emg)
                { packet_drop_emg++;
                  nodes_emg[sensor_id].erase(nodes_emg[sensor_id].begin());
                  emg_delay_time[sensor_id].erase(emg_delay_time[sensor_id].begin()); }
            else
                { packet_drop++;
                  nodes[sensor_id].erase(nodes[sensor_id].begin());
                  delay_time[sensor_id].erase(delay_time[sensor_id].begin()); }
            blacklist[ch_idx]++;
            }
        nrf_mcu_transition(sn.mcu,    NRF_PowerMode::SLEEP, slot_end - now_us());
        nrf_mcu_transition(coord.mcu, NRF_PowerMode::SLEEP, slot_end - now_us());
        radio_transition(sn.radio,    NRF_RadioState::DISABLED, slot_end - now_us());
        radio_transition(coord.radio, NRF_RadioState::DISABLED, slot_end - now_us());
        sn.battery.drain(sn.mcu.energy_J    + sn.radio.energy_J,    NRF_VDD_V);
        coord.battery.drain(coord.mcu.energy_J + coord.radio.energy_J, NRF_VDD_V);
        wait_until_us(slot_end);
        return;
        }

    // ---- Sensor: encode + EasyDMA load + TXEN ----
    nrf_mcu_transition(sn.mcu, NRF_PowerMode::ACTIVE, NRF_ENCODE_US);
    sn.radio.seq_num++;
    const double tx_prep    = nrf_tx_total_prep_us(psdu_bytes);
    const double load_start = slot_start + macTsTxOffset_us - tx_prep;
    nrf_radio_txen(sn.radio, ch_idx, psdu_bytes, load_start);
    nrf_mcu_transition(sn.mcu, NRF_PowerMode::LOW_POWER,
                       macTsTxOffset_us + data_tx - NRF_ENCODE_US - tx_prep);

    // ---- First data exchange: P1 + ACK1 ----
    wait_until_us(slot_start + macTsTxOffset_us);
    radio_transition(sn.radio,    NRF_RadioState::TX_PREAMBLE, bytes_to_us(PHY_SHR_BYTES));
    radio_transition(sn.radio,    NRF_RadioState::TX_FRAME,    bytes_to_us(PHY_PHR_BYTES + psdu_bytes));
    radio_transition(coord.radio, NRF_RadioState::RX,          data_tx);
    const double data_end = slot_start + macTsTxOffset_us + data_tx;
    wait_until_us(data_end);

    // Coordinator reads frame via EasyDMA
    const double dma_r = nrf_dma_read_us(psdu_bytes);
    nrf_mcu_transition(coord.mcu, NRF_PowerMode::ACTIVE, dma_r + NRF_REG_WRITE_US);
    dma_overhead_us += dma_r + NRF_REG_WRITE_US;

    // Coordinator sends ACK
    const double ack_start = data_end + macTsRxAckDelay_us;
    wait_until_us(ack_start);
    radio_transition(coord.radio, NRF_RadioState::STANDBY, macTsRxAckDelay_us);
    radio_transition(coord.radio, NRF_RadioState::TX_ACK,  PHY_ACK_TX_US);
    coord.radio.state = NRF_RadioState::STANDBY;
    dma_overhead_us += NRF_REG_WRITE_US;
    nrf_mcu_transition(coord.mcu, NRF_PowerMode::LOW_POWER, PHY_ACK_TX_US);

    // Sensor receives ACK
    radio_transition(sn.radio, NRF_RadioState::STANDBY, macTsTxAckDelay_us);
    radio_transition(sn.radio, NRF_RadioState::RXIDLE,  macTsAckWait_us);
    radio_transition(sn.radio, NRF_RadioState::RX,      PHY_ACK_TX_US);
    sn.radio.state = NRF_RadioState::STANDBY;
    nrf_mcu_transition(sn.mcu, NRF_PowerMode::ACTIVE, NRF_DMA_US_PER_BYTE);
    const double exchange_end = ack_start + PHY_ACK_TX_US;
    wait_until_us(exchange_end);

    // ---- Deliver or drop P1 ----
    const bool link_ok = lqi_acceptable(lqi_val, dt);
    const bool life_ok = (latency <= PACKET_LIFETIME_US);

    if(link_ok && life_ok)
        {
        if(send_emg)
            { nodes_emg[sensor_id][0].payload.lqi =
                  static_cast<uint8_t>(corr_to_lqi(ber_to_corr(sensor_ber[sensor_id])));
              emg_packet_count[sensor_id]++;
              latency_e[sensor_id] = running_mean(latency_e[sensor_id], latency,
                                                  emg_packet_count[sensor_id]);
              nodes_emg[sensor_id].erase(nodes_emg[sensor_id].begin());
              emg_delay_time[sensor_id].erase(emg_delay_time[sensor_id].begin()); }
        else
            { nodes[sensor_id][0].payload.lqi =
                  static_cast<uint8_t>(corr_to_lqi(ber_to_corr(sensor_ber[sensor_id])));
              packet_count[sensor_id]++;
              latency_n[sensor_id] = running_mean(latency_n[sensor_id], latency,
                                                  packet_count[sensor_id]);
              nodes[sensor_id].erase(nodes[sensor_id].begin());
              delay_time[sensor_id].erase(delay_time[sensor_id].begin()); }
        cfp_packet++;
        slot_used++;
        for(auto& ne : neighbor_table[sensor_id])
            if(ne.short_addr == 0)
                { ne.link_quality = lqi_val; ne.num_rx++; break; }
        { lock_guard<mutex> rlk(realloc_mutex);
          ra_stats[sensor_id].success[ch_off % HOPPING_SEQ_LEN]++; }
        }
    else
        {
        if(send_emg)
            { packet_drop_emg++;
              nodes_emg[sensor_id].erase(nodes_emg[sensor_id].begin());
              emg_delay_time[sensor_id].erase(emg_delay_time[sensor_id].begin()); }
        else
            { packet_drop++;
              nodes[sensor_id].erase(nodes[sensor_id].begin());
              delay_time[sensor_id].erase(delay_time[sensor_id].begin()); }
        if(!link_ok) blacklist[ch_idx]++;
        }

    // ---- Burst loop [BU1-BU4] ----
    int    burst_count = 0;
    double t_after_ack = exchange_end;

    while(burst_count < BURST_MAX_PACKETS - 1)
        {
        const bool b_has_emg    = !nodes_emg[sensor_id].empty();
        const bool b_has_normal = !nodes[sensor_id].empty();
        if(!b_has_emg && !b_has_normal) break;

        const bool b_send_emg = (!b_has_normal) ||
            (b_has_emg && emg_delay_time[sensor_id][0] <= delay_time[sensor_id][0]);

        int b_payload = b_send_emg ? nodes_emg[sensor_id][0].data_size
                                   : nodes[sensor_id][0].data_size;
        b_payload = min(b_payload, PHY_MAX_PAYLOAD);
        const int b_psdu = b_payload + PHY_FCS_BYTES;

        if(compute_burst_capacity(b_psdu, t_after_ack, slot_end) <= 0)
            { burst_capacity_miss++; break; }

        const int b_lqi = get_lqi(sensor_id);
        const int b_dt  = b_send_emg ? 0 : 3;
        if(!lqi_acceptable(b_lqi, b_dt)) break;

        { lock_guard<mutex> rlk(realloc_mutex);
          ra_stats[sensor_id].attempts[ch_off % HOPPING_SEQ_LEN]++; }

        // Sensor: reload EasyDMA + TXRU (fast re-lock, same channel)
        nrf_mcu_transition(sn.mcu, NRF_PowerMode::ACTIVE, NRF_ENCODE_US);
        sn.radio.seq_num++;
        const double b_dma = nrf_dma_load_us(b_psdu);
        radio_transition(sn.radio, NRF_RadioState::STANDBY, b_dma);
        sn.radio.tx_buf_bytes = b_psdu;
        dma_overhead_us += b_dma;
        const double b_ramp = NRF_REG_WRITE_US + NRF_RAMPUP_US;
        radio_transition(sn.radio, NRF_RadioState::TXRU, b_ramp);
        sn.radio.state = NRF_RadioState::TX_PREAMBLE;

        const double b_data_tx  = bytes_to_us(PHY_SHR_BYTES + PHY_PHR_BYTES + b_psdu);
        const double b_tx_start = t_after_ack + BURST_TURNAROUND_US + b_dma + b_ramp;
        wait_until_us(b_tx_start);

        radio_transition(sn.radio,    NRF_RadioState::TX_PREAMBLE, bytes_to_us(PHY_SHR_BYTES));
        radio_transition(sn.radio,    NRF_RadioState::TX_FRAME,    bytes_to_us(PHY_PHR_BYTES + b_psdu));
        radio_transition(coord.radio, NRF_RadioState::RX,          b_data_tx);
        const double b_data_end = b_tx_start + b_data_tx;
        wait_until_us(b_data_end);

        const double b_dma_r = nrf_dma_read_us(b_psdu);
        nrf_mcu_transition(coord.mcu, NRF_PowerMode::ACTIVE, b_dma_r + NRF_REG_WRITE_US);
        dma_overhead_us += b_dma_r + NRF_REG_WRITE_US;

        const double b_ack_start = b_data_end + macTsRxAckDelay_us;
        wait_until_us(b_ack_start);
        radio_transition(coord.radio, NRF_RadioState::STANDBY, macTsRxAckDelay_us);
        radio_transition(coord.radio, NRF_RadioState::TX_ACK,  PHY_ACK_TX_US);
        coord.radio.state = NRF_RadioState::STANDBY;
        dma_overhead_us += NRF_REG_WRITE_US;
        nrf_mcu_transition(coord.mcu, NRF_PowerMode::LOW_POWER, PHY_ACK_TX_US);

        radio_transition(sn.radio, NRF_RadioState::STANDBY, macTsTxAckDelay_us);
        radio_transition(sn.radio, NRF_RadioState::RXIDLE,  macTsAckWait_us);
        radio_transition(sn.radio, NRF_RadioState::RX,      PHY_ACK_TX_US);
        sn.radio.state = NRF_RadioState::STANDBY;
        nrf_mcu_transition(sn.mcu, NRF_PowerMode::ACTIVE, NRF_DMA_US_PER_BYTE);
        const double b_exchange_end = b_ack_start + PHY_ACK_TX_US;
        wait_until_us(b_exchange_end);
        t_after_ack = b_exchange_end;

        const double b_enqueue_t = b_send_emg ? emg_delay_time[sensor_id][0]
                                              : delay_time[sensor_id][0];
        const double b_latency   = b_exchange_end - b_enqueue_t;
        if(b_send_emg)
            { emg_packet_count[sensor_id]++;
              latency_e[sensor_id] = running_mean(latency_e[sensor_id], b_latency,
                                                  emg_packet_count[sensor_id]);
              nodes_emg[sensor_id].erase(nodes_emg[sensor_id].begin());
              emg_delay_time[sensor_id].erase(emg_delay_time[sensor_id].begin()); }
        else
            { packet_count[sensor_id]++;
              latency_n[sensor_id] = running_mean(latency_n[sensor_id], b_latency,
                                                  packet_count[sensor_id]);
              nodes[sensor_id].erase(nodes[sensor_id].begin());
              delay_time[sensor_id].erase(delay_time[sensor_id].begin()); }
        cfp_packet++;
        slot_used++;
        burst_count++;
        burst_packets_extra++;
        { lock_guard<mutex> rlk(realloc_mutex);
          ra_stats[sensor_id].success[ch_off % HOPPING_SEQ_LEN]++; }
        } // end burst loop

    if(burst_count > 0) burst_events++;

    // Both nodes return to SLEEP for the rest of the slot
    nrf_mcu_transition(sn.mcu,    NRF_PowerMode::SLEEP, slot_end - now_us());
    nrf_mcu_transition(coord.mcu, NRF_PowerMode::SLEEP, slot_end - now_us());
    sn.battery.drain(sn.mcu.energy_J,       NRF_VDD_V);
    sn.battery.drain(sn.radio.energy_J,     NRF_VDD_V);
    coord.battery.drain(coord.mcu.energy_J,   NRF_VDD_V);
    coord.battery.drain(coord.radio.energy_J, NRF_VDD_V);
    wait_until_us(slot_end);
    }

// ============================================================
// SECTION I: INITIAL SCHEDULE CONSTRUCTION
//
// Builds 9 entries in tsch_link_table[]:
//   Slot 0:    EB shared link  (coordinator broadcasts)
//   Slots 1–8: dedicated sensor links, one per sensor
//
// Each sensor starts with channel offset = sensor_index + 1,
// giving 8 different physical channels from the start.
// ============================================================
void init_schedule()
    {
    num_links = 0;
    uint16_t handle = 0;

    // Slot 0: Enhanced Beacon shared link
    const int eb_phy = channel_index_to_physical(get_tsch_channel(0, 0));
    tsch_link_table[num_links++] = {
        handle++, SLOTFRAME_HANDLE, EB_SLOT, 0,
        LINK_OPT_TX | LINK_OPT_SHARED | LINK_OPT_TIMEKEEPING,
        LINK_TYPE_ADVERTISING,
        static_cast<uint16_t>(0xFFFF), -1,
        eb_phy, nrf_freq_reg(eb_phy) };

    // Slots 1–8: one dedicated link per sensor
    for(int i = 0; i < number_of_sensors; i++)
        {
        const int ch_off = i + 1;
        const int phy_ch = channel_index_to_physical(get_tsch_channel(0, ch_off));
        tsch_link_table[num_links++] = {
            handle++, SLOTFRAME_HANDLE,
            static_cast<uint16_t>(SENSOR_SLOT_BASE + i),
            static_cast<uint16_t>(ch_off),
            LINK_OPT_RX, LINK_TYPE_NORMAL,
            static_cast<uint16_t>(i + 1), i,
            phy_ch, nrf_freq_reg(phy_ch) };
        ra_stats[i].current_ch_offset = ch_off;
        ra_stats[i].current_slot      = SENSOR_SLOT_BASE + i;
        }
    }

// ============================================================
// SECTION I2: PERIODIC RESOURCE REALLOCATION  [RA1-RA5]
//
// Called every RESOURCE_ALLOC_PERIOD_SF slotframes (~2.7 s).
//
// Step 1  Measure queue sizes (brief per-sensor locks).
// Step 2  Score each sensor by delivery ratio on current channel.
//         Neutral score = 0.5 when no history.
// Step 3  [RA2] Select best channel offset per sensor, skipping
//         channels with blacklist count > 5.
// Step 4  [RA3] Sort sensors by queue size descending.
//         Busiest sensor gets slot 1 (lowest latency).
// Step 5  Apply to tsch_link_table[] and log each change.
//         [RA4] New schedule sent to all sensors in next EB.
// Step 6  [RA5] Reset per-period statistics.
// ============================================================
void reallocate_resources(int sf_count)
    {
    // Step 1: read queue sizes
    int queue_sizes[number_of_sensors];
    for(int i = 0; i < number_of_sensors; i++)
        { lock_guard<mutex> qlk(nodes_mtx[i]);
          queue_sizes[i] = static_cast<int>(nodes[i].size() + nodes_emg[i].size()); }

    lock_guard<mutex> rlk(realloc_mutex);

    // Step 2: score each sensor
    struct SensorScore { int sid; double rate; int queue; };
    vector<SensorScore> scores;
    for(int i = 0; i < number_of_sensors; i++)
        {
        const int off = ra_stats[i].current_ch_offset % HOPPING_SEQ_LEN;
        double rate = 0.5;
        if(ra_stats[i].attempts[off] > 0)
            rate = static_cast<double>(ra_stats[i].success[off])
                 / ra_stats[i].attempts[off];
        scores.push_back({ i, rate, queue_sizes[i] });
        }

    // Step 3: best channel offset per sensor  [RA2]
    int new_ch_offset[number_of_sensors];
    for(int i = 0; i < number_of_sensors; i++)
        {
        int    best_off  = ra_stats[i].current_ch_offset;
        double best_rate = -1.0;
        for(int c = 1; c <= HOPPING_SEQ_LEN; c++)
            {
            const int off    = c % HOPPING_SEQ_LEN;
            const int phy_ch = get_tsch_channel(global_asn, c) % NO_OF_CHANNELS;
            if(blacklist[phy_ch] > 5) continue;
            double rate = 0.5;
            if(ra_stats[i].attempts[off] > 0)
                rate = static_cast<double>(ra_stats[i].success[off])
                     / ra_stats[i].attempts[off];
            if(rate > best_rate) { best_rate = rate; best_off = c; }
            }
        new_ch_offset[i] = best_off;
        }

    // Step 4: sort by queue size — busiest gets earliest slot  [RA3]
    sort(scores.begin(), scores.end(),
         [](const SensorScore& a, const SensorScore& b){ return a.queue > b.queue; });

    // Step 5: apply new assignments, log changes
    for(int rank = 0; rank < number_of_sensors; rank++)
        {
        const int sid     = scores[rank].sid;
        const int new_slot = SENSOR_SLOT_BASE + rank;
        const int new_ch   = new_ch_offset[sid];
        const int new_phy  = channel_index_to_physical(get_tsch_channel(global_asn, new_ch));

        for(int li = 0; li < num_links; li++)
            {
            if(tsch_link_table[li].sensor_id != sid) continue;
            const int old_slot = tsch_link_table[li].timeslot;
            const int old_ch   = tsch_link_table[li].channel_offset;
            const int old_phy  = tsch_link_table[li].phy_channel;

            if(old_slot != new_slot || old_ch != new_ch)
                realloc_log.push_back({ realloc_count, sf_count, sid,
                    old_slot, new_slot, old_ch, new_ch, old_phy, new_phy,
                    scores[rank].rate });

            tsch_link_table[li].timeslot       = static_cast<uint16_t>(new_slot);
            tsch_link_table[li].channel_offset = static_cast<uint16_t>(new_ch);
            tsch_link_table[li].phy_channel    = new_phy;
            tsch_link_table[li].freq_reg       = nrf_freq_reg(new_phy);
            ra_stats[sid].current_ch_offset    = new_ch;
            ra_stats[sid].current_slot         = new_slot;
            break;
            }
        }
    realloc_count++;

    // Step 6: reset per-period statistics  [RA5]
    for(int i = 0; i < number_of_sensors; i++)
        { fill(begin(ra_stats[i].success),  end(ra_stats[i].success),  0);
          fill(begin(ra_stats[i].attempts), end(ra_stats[i].attempts), 0); }
    }

// ============================================================
// SECTION J: TSCH SLOT LOOP + RESULTS OUTPUT
// ============================================================
void tsch_slot_loop()
    {
    // Initialise all sensors to SCANNING state
    for(int i = 0; i < number_of_sensors; i++)
        {
        tsch_sync[i]   = TschSyncState{};
        assoc_rec[i]   = AssocRecord{};
        csma_sensor[i].reset();
        sensor_nodes[i+1].mcu.mode   = NRF_PowerMode::SLEEP;
        sensor_nodes[i+1].radio.state = NRF_RadioState::DISABLED;
        }
    sensor_nodes[0].mcu.mode   = NRF_PowerMode::SLEEP;
    sensor_nodes[0].radio.state = NRF_RadioState::DISABLED;

    // Main slot loop — runs for 120 real seconds
    while(!sim_done())
        {
        for(int s = 0; s < SLOTFRAME_SIZE && !sim_done(); s++)
            {
            const double slot_start = now_us();
            advance_asn();
            const uint64_t asn = global_asn;
            global_slot_count++;

            // Fire any pending events before this slot executes [ED4]
            process_due_events();

            if(s == EB_SLOT)
                execute_eb_slot(asn, slot_start);
            else
                {
                const int sid = get_sensor_for_slot(s);
                execute_rx_slot(sid, asn, slot_start);
                }

            wait_until_us(slot_start + macTsTimeslotLength_us);
            }

        slotframe_count++;
        if(slotframe_count > 0 && slotframe_count % RESOURCE_ALLOC_PERIOD_SF == 0)
            {
            reallocate_resources(slotframe_count);
            cout << "[RA] Reallocation #" << realloc_count
                 << " at slotframe " << slotframe_count << "\n";
            }
        }

    // ============================================================
    // RESULTS OUTPUT
    // ============================================================

    int    total_normal  = 0, total_emg = 0, total_dropbuf = 0;
    double total_lat_n   = 0.0, total_lat_e = 0.0;
    for(int i = 0; i < number_of_sensors; i++)
        { total_normal  += packet_count[i];
          total_emg     += emg_packet_count[i];
          total_lat_n   += latency_n[i];
          total_lat_e   += latency_e[i];
          total_dropbuf += packet_drop_buffer[i]; }
    const int    total_gen     = count_p + emg_count_p;
    const int    total_dropped = packet_drop + packet_drop_emg;
    const double throughput    = static_cast<double>(cfp_packet + cap_packet)
                                 * PHY_MAX_PAYLOAD * 8.0 / SIM_TIME_S / 1024.0;

    cout << "\n╔══════════════════════════════════════════════════════════╗\n";
    cout <<   "║  nRF52840 TSCH Simulation Results                       ║\n";
    cout <<   "╚══════════════════════════════════════════════════════════╝\n";

    // ---- Association statistics ----
    cout << "\n╔══════════════════════════════════════════════════════════╗\n";
    cout <<   "║  Association / Disassociation  [AS1-AS4]                ║\n";
    cout <<   "╚══════════════════════════════════════════════════════════╝\n";
    cout << "[ASSOC] Requests sent           = " << assoc_req_sent_total  << "\n";
    cout << "[ASSOC] Successful associations = " << assoc_resp_recv_total << "\n";
    cout << "[ASSOC] Collisions in slot 0    = " << assoc_collision_total << "\n";
    cout << "[ASSOC] Failed (poor LQI)       = " << assoc_fail_lqi_total  << "\n";
    cout << "[ASSOC] Disassoc (beacon loss)  = " << disassoc_involuntary  << "\n";
    cout << "[ASSOC] Disassoc (voluntary)    = " << disassoc_voluntary    << "\n";
    cout << "[ASSOC] aMaxLostBeacons         = " << aMaxLostBeacons       << "\n";
    cout << "[ASSOC] AssocReq frame          = " << ASSOC_REQ_PSDU
         << " bytes (" << ASSOC_REQ_TX_US  << " µs)\n";
    cout << "[ASSOC] AssocResp frame         = " << ASSOC_RESP_PSDU
         << " bytes (" << ASSOC_RESP_TX_US << " µs)\n";
    cout << "[ASSOC] Disassoc frame          = " << DISASSOC_PSDU
         << " bytes (" << DISASSOC_TX_US   << " µs)\n";

    cout << "\n[ASSOC] Per-sensor state:\n";
    cout << "  Sensor | State         | ShortAddr | Attempts | Assocs\n";
    cout << "  -------+---------------+-----------+----------+-------\n";
    for(int i = 0; i < number_of_sensors; i++)
        {
        const auto& ar = assoc_rec[i];
        const char* st;
        switch(ar.state)
            { case AssocState::SCANNING:      st="SCANNING      "; break;
              case AssocState::JOINING:       st="JOINING       "; break;
              case AssocState::REQUESTING:    st="REQUESTING    "; break;
              case AssocState::ASSOCIATED:    st="ASSOCIATED    "; break;
              case AssocState::DISASSOCIATED: st="DISASSOCIATED "; break;
              default:                        st="UNKNOWN       "; break; }
        cout << "  S" << i << "     | " << st
             << " | 0x" << hex << setw(4) << setfill('0') << ar.short_addr
             << dec << setfill(' ')
             << "    | " << setw(8) << ar.req_attempts
             << " | " << setw(6) << ar.total_assoc << "\n";
        }

    // ---- CSMA-CA statistics ----
    cout << "\n╔══════════════════════════════════════════════════════════╗\n";
    cout <<   "║  Per-Sensor CSMA-CA in Slot 0  [CS1-CS3]                ║\n";
    cout <<   "╚══════════════════════════════════════════════════════════╝\n";
    cout << "[CSMA] macMinBE              = " << MAC_MIN_BE << "\n";
    cout << "[CSMA] macMaxBE              = " << MAC_MAX_BE << "\n";
    cout << "[CSMA] macMaxCSMABackoffs    = " << MAC_MAX_CSMA_BACKOFFS << "\n";
    cout << "[CSMA] CW = 2 (two consecutive clear CCAs required)\n";
    cout << "[CSMA] Backoff unit          = " << aUnitBackoffPeriod_us << " µs\n";
    cout << "[CSMA] CCA duration          = " << NRF_CCA_DURATION_US  << " µs\n";
    cout << "[CSMA] Collisions detected   = " << assoc_collision_total << "\n";

    // ---- Packet statistics ----
    cout << "\n[PKT] Normal delivered      = " << total_normal    << "\n";
    cout << "[PKT] Emergency delivered   = " << total_emg       << "\n";
    cout << "[PKT] Normal generated      = " << count_p         << "\n";
    cout << "[PKT] Emergency generated   = " << emg_count_p     << "\n";
    cout << "[PKT] Dedicated slot pkts   = " << cfp_packet      << "\n";
    cout << "[PKT] Shared slot pkts      = " << cap_packet      << "\n";
    cout << "[PKT] Dropped (lifetime/LQI)= " << total_dropped   << "\n";
    cout << "[PKT] Dropped (buffer full) = " << total_dropbuf   << "\n";
    cout << "[PKT] Drop probability      = "
         << (total_gen > 0 ? static_cast<double>(total_dropped+total_dropbuf)/total_gen : 0.0) << "\n";
    cout << "[PKT] Reliability (all)     = "
         << (total_gen > 0 ? static_cast<double>(total_normal+total_emg)/total_gen : 0.0) << "\n";
    cout << "[PKT] Reliability (emg)     = "
         << (emg_count_p > 0 ? static_cast<double>(total_emg)/emg_count_p : 0.0) << "\n";
    cout << "[PKT] Throughput            = " << throughput << " Kbps\n";

    // ---- Event-driven generation statistics [ED] ----
    cout << "\n╔══════════════════════════════════════════════════════════╗\n";
    cout <<   "║  Event-Driven Packet Generation  [ED]                   ║\n";
    cout <<   "╚══════════════════════════════════════════════════════════╝\n";
    cout << "[ED] Mechanism        = BME280 DRDY interrupt (simulated)\n";
    cout << "[ED] Trigger          = time-based: fires every " << fixed
         << setprecision(1) << BME280Sensor::BME280_SAMPLE_PERIOD_US/1000.0
         << " ms (T_sample = T_acq)\n";
    cout << "[ED] T_acq            = " << setprecision(1)
         << BME280_MEASURE_US/1000.0 << " ms measure + "
         << 2.0*BME280_I2C_US/1000.0 << " ms I2C = "
         << BME280Sensor::BME280_SAMPLE_PERIOD_US/1000.0 << " ms total\n";
    cout << "[ED] Sampling rate    = " << setprecision(1)
         << 1000000.0 / BME280Sensor::BME280_SAMPLE_PERIOD_US
         << " acquisitions/s per sensor\n";
    cout << "[ED] Delivery rate    = " << setprecision(1)
         << 1000000.0 / SLOTFRAME_DUR_US
         << " slots/s per sensor (1 per slotframe)\n";
    cout << "[ED] Queue fill rate  = "
         << setprecision(1)
         << (1000000.0/BME280Sensor::BME280_SAMPLE_PERIOD_US)
          / (1000000.0/SLOTFRAME_DUR_US)
         << " packets queued per delivery slot\n";
    cout << "[ED] Packet size      = " << PAYLOAD_HEADER_BYTES << " bytes (no padding)\n";
    cout << "[ED] Normal packets   = " << count_p << "\n";
    cout << "[ED] Emergency pkts   = " << emg_count_p << "\n";
    cout << "[ED] Total generated  = " << count_p + emg_count_p << "\n";
    cout << "[ED] Acq cycles total = " << sensor_acq_total << "\n";
    cout << "[ED] Thread 0 removed = YES (no packet_generator thread)\n\n";
    cout << "[ED] Emergency thresholds applied per DRDY:\n";
    cout << "     Temperature > " << BME280_THRESH_TEMP_C  << " °C\n";
    cout << "     Humidity    > " << BME280_THRESH_HUM_PCT << " %RH\n";
    cout << "     Pressure    > " << BME280_THRESH_P_HIGH  << " hPa\n";
    cout << "     Pressure    < " << BME280_THRESH_P_LOW   << " hPa\n";

    // ---- Latency ----
    cout << "\n[LAT] Normal avg latency    = "
         << total_lat_n / number_of_sensors << " µs\n";
    cout << "[LAT] Emergency avg latency = "
         << total_lat_e / number_of_sensors << " µs\n";

    // ---- Burst statistics ----
    cout << "\n[BU] Slots with burst        = " << burst_events        << "\n";
    cout << "[BU] Extra packets via burst = " << burst_packets_extra  << "\n";
    cout << "[BU] Capacity misses         = " << burst_capacity_miss  << "\n";
    if(burst_events > 0)
        cout << "[BU] Avg extra pkts/burst    = " << fixed << setprecision(2)
             << static_cast<double>(burst_packets_extra) / burst_events << "\n";

    // ---- Per-node energy table ----
    cout << "\n╔══════════════════════════════════════════════════════════════════╗\n";
    cout <<   "║  Per-Node Energy — nRF52840 SoC + BME280                        ║\n";
    cout <<   "╠═══════════╦══════════════╦══════════════╦══════════════╦═════════╣\n";
    cout <<   "║  Node     ║  CPU (mJ)    ║  Radio (mJ)  ║  BME280 (mJ) ║ SOC (%) ║\n";
    cout <<   "╠═══════════╬══════════════╬══════════════╬══════════════╬═════════╣\n";
    double tot_mcu=0.0, tot_radio=0.0, tot_sens=0.0;
    for(int i = 0; i <= number_of_sensors; i++)
        {
        const SensorNode& sn = sensor_nodes[i];
        const double Em = sn.mcu.energy_J     * 1000.0;
        const double Er = sn.radio.energy_J   * 1000.0;
        const double Es = sn.sensors.energy_J * 1000.0;
        tot_mcu   += sn.mcu.energy_J;
        tot_radio += sn.radio.energy_J;
        tot_sens  += sn.sensors.energy_J;
        const string nm = (i==0) ? "Coord     " : "Sensor "+to_string(i)+"   ";
        cout << "║ " << nm
             << "║  " << setw(10) << fixed << setprecision(3) << Em
             << "  ║  " << setw(10) << Er
             << "  ║  " << setw(10) << Es
             << "  ║  " << setw(5)  << setprecision(1) << sn.battery.soc_pct()
             << "  ║\n";
        }
    cout << "╚═══════════╩══════════════╩══════════════╩══════════════╩═════════╝\n";

    const double tot_all = (tot_mcu + tot_radio + tot_sens) * 1000.0;
    cout << "\n[E] Total CPU energy        = " << tot_mcu   * 1000.0 << " mJ\n";
    cout << "[E] Total radio energy      = " << tot_radio * 1000.0 << " mJ\n";
    cout << "[E] Total BME280 energy     = " << tot_sens  * 1000.0 << " mJ\n";
    cout << "[E] Grand total             = " << tot_all            << " mJ\n";
    const double sum = tot_mcu + tot_radio + tot_sens;
    if(sum > 0.0)
        cout << "[E] Energy share: CPU=" << 100.0*tot_mcu/sum << "% "
             << "Radio=" << 100.0*tot_radio/sum << "% "
             << "BME280=" << 100.0*tot_sens/sum << "%\n";

    // ---- MCU / CPU statistics ----
    cout << "\n[CPU] Per-node ARM Cortex-M4F stats:\n";
    for(int i = 0; i <= number_of_sensors; i++)
        {
        const NRF_MCUDevice& m = sensor_nodes[i].mcu;
        const string n = (i==0) ? "Coord" : "S"+to_string(i);
        cout << "  " << n << ": wakeups=" << m.wakeups
             << "  active=" << setprecision(1) << m.active_us/1000.0 << " ms"
             << "  sleep="  << m.sleep_us/1000.0 << " ms\n";
        }

    // ---- BME280 sensor readings ----
    cout << "\n[BME280] Acquisition cycles = " << sensor_acq_total << "\n";
    cout << "[BME280] Latest readings:\n";
    for(int i = 1; i <= number_of_sensors; i++)
        {
        const SensorReading& rd = sensor_nodes[i].sensors.reading;
        cout << "  S" << i
             << ": T=" << fixed << setprecision(1) << rd.temperature_C << " °C"
             << "  H=" << rd.humidity_pct << " %RH"
             << "  P=" << rd.pressure_hPa << " hPa"
             << "  SOC=" << sensor_nodes[i].battery.soc_pct() << "%\n";
        }

    // ---- Battery ----
    cout << "\n[BAT] Capacity = " << BATTERY_CAPACITY_J << " J (2×AA @ 3.0V)\n";
    for(int i = 1; i <= number_of_sensors; i++)
        {
        const Battery& bat = sensor_nodes[i].battery;
        cout << "  S" << i
             << ": drawn=" << setprecision(3) << bat.total_drawn_J * 1000.0 << " mJ"
             << "  SOC="   << setprecision(1) << bat.soc_pct() << "%"
             << "  power=" << setprecision(3) << bat.total_drawn_J/SIM_TIME_S*1000.0 << " mW"
             << "  life="  << setprecision(1) << bat.lifetime_s()/86400.0 << " days\n";
        }

    // ---- Radio performance ----
    cout << "\n[RADIO] PLL ramp-ups (40 µs fast mode) = " << radio_rampup_count    << "\n";
    cout << "[RADIO] EasyDMA overhead                = " << dma_overhead_us        << " µs\n";
    cout << "[RADIO] TX buffer overflows             = " << tx_overflow_count      << "\n";
    cout << "[RADIO] RX buffer overflows             = " << rx_overflow_count      << "\n";
    cout << "[RADIO] CCA before RSSI settled         = " << cca_miss_count         << "\n";

    // ---- Path loss model summary [PL] ----
    cout << "\n[PL] Log-Distance Path Loss model (n=" << PL_EXPONENT
         << ", PL(1m)=" << PL_REF_DB << " dB, σ=" << PL_FADING_STD << " dB):\n";
    cout << "  Sensor | Dist(m) | PL(dB) | P_rx(dBm) | BER(no fading)\n";
    cout << "  -------+---------+--------+-----------+---------------\n";
    for(int i = 0; i < number_of_sensors; i++)
        {
        const double d   = SENSOR_DIST_M[i];
        const double pl  = path_loss_db(d);
        const double prx = rx_power_dbm(d);
        const double ber = rx_power_to_ber(prx);
        cout << "  S" << i
             << "     | " << fixed << setprecision(0) << setw(7) << d
             << " | " << setprecision(1) << setw(6) << pl
             << " | " << setw(9) << prx
             << " | " << scientific << setprecision(3) << ber
             << "\n";
        }
    cout << defaultfloat;

    // ---- TSCH metrics ----
    cout << "\n[TSCH] Slotframes   = " << slotframe_count << "\n";
    cout << "[TSCH] Final ASN    = " << global_asn      << "\n";
    cout << "[TSCH] Slot util.   = "
         << (slot_total > 0 ? static_cast<double>(slot_used)/slot_total : 0.0) << "\n";
    cout << "[TSCH] CUI (LQI)    = "
         << (cui_count > 0 ? cui_lqi_sum/cui_count : 0.0) << "\n";

    // ---- Resource reallocation log ----
    cout << "\n[RA] Reallocation rounds = " << realloc_count      << "\n";
    cout << "[RA] Changes logged      = " << realloc_log.size()  << "\n";
    if(!realloc_log.empty())
        {
        cout << "\n[RA] Change log (last 16 entries):\n";
        cout << "  #   | SF   | Sensor | Slot old→new | ChOff old→new | PhyCh old→new | Rate\n";
        cout << "  ----+------+--------+--------------+---------------+---------------+-----\n";
        const int start = static_cast<int>(realloc_log.size()) - 16;
        for(int i = max(0,start); i < static_cast<int>(realloc_log.size()); i++)
            {
            const auto& ev = realloc_log[i];
            cout << "  " << setw(3) << ev.event_num
                 << " | " << setw(4) << ev.slotframe
                 << " | S" << setw(5) << ev.sensor_id
                 << " | " << setw(5) << ev.old_slot      << "→" << setw(4) << ev.new_slot
                 << " | " << setw(6) << ev.old_ch_offset << "→" << setw(6) << ev.new_ch_offset
                 << " | CH" << setw(2) << ev.old_phy_ch  << "→CH" << setw(2) << ev.new_phy_ch
                 << " | " << fixed << setprecision(3) << ev.delivery_rate << "\n";
            }
        }

    // ---- Final link table ----
    cout << "\n[SCHED] Final link table:\n";
    for(int i = 0; i < num_links; i++)
        {
        const TschLink& lk = tsch_link_table[i];
        const int freq_mhz = 2405 + 5 * (lk.phy_channel - 11);
        cout << "  Slot " << lk.timeslot
             << " | CH"   << lk.phy_channel
             << " (" << freq_mhz << " MHz)"
             << " | FREQ_REG=" << lk.freq_reg
             << (lk.sensor_id < 0 ? " [EB/SHARED]"
                                  : " [S" + to_string(lk.sensor_id) + "]") << "\n";
        }

    // ---- Channel blacklist ----
    cout << "\n[CH] Blacklist: ";
    bool any_bl = false;
    for(int c = 0; c < NO_OF_CHANNELS; c++)
        if(blacklist[c]) { cout << "ch" << c << "=" << blacklist[c] << " "; any_bl=true; }
    if(!any_bl) cout << "none";
    cout << "\n";
    }

// ============================================================
// SECTION K: PACKET GENERATION
// ============================================================

// Enqueue one normal data packet for sensor sid
void packet_generation(int sid, int pgr, int dtr_rate, int ds)
    {
    SensorNode& sn = sensor_nodes[sid + 1];
    node_parameters nd;
    nd.data_size            = min(ds, PHY_MAX_PAYLOAD);
    nd.data_generation_rate = pgr;
    nd.frequency_rate       = dtr_rate;
    nd.data_type            = 3; // normal
    nd.no_trans             = 0;
    nd.seq_num              = sn.radio.seq_num & 0xFF;
    nd.payload              = encode_payload(sn, 3, global_slot_count);

    lock_guard<mutex> lk(nodes_mtx[sid]);
    if(static_cast<int>(nodes[sid].size()) < max_buffer_size[sid])
        { nodes[sid].push_back(nd); delay_time[sid].push_back(now_us()); }
    else
        packet_drop_buffer[sid]++;
    }

// Enqueue one emergency packet for sensor sid
void packet_generation_emg(int sid, int pgr_emg, int dtr_rate, int ds)
    {
    SensorNode& sn = sensor_nodes[sid + 1];
    node_parameters nd;
    nd.data_size            = min(ds, PHY_MAX_PAYLOAD);
    nd.data_generation_rate = pgr_emg;
    nd.frequency_rate       = dtr_rate;
    nd.data_type            = 0; // emergency
    nd.no_trans             = 0;
    nd.seq_num              = sn.radio.seq_num & 0xFF;
    nd.payload              = encode_payload(sn, 0, global_slot_count);

    lock_guard<mutex> lk(nodes_mtx[sid]);
    if(static_cast<int>(nodes_emg[sid].size()) < max_buffer_size[sid])
        { nodes_emg[sid].push_back(nd); emg_delay_time[sid].push_back(now_us()); }
    else
        packet_drop_buffer[sid]++;
    }

// ============================================================
// SECTION L1: DEDICATED HIGH-SPEED SENSOR SAMPLING THREAD
//
// This thread runs continuously for all 8 sensors, independently
// of the TSCH slot loop.  It models the nRF52840 timer ISR that
// triggers a new BME280 forced-mode acquisition at a fixed rate.
//
// Hardware constraint enforced: T_sample > T_acq + T_conv
//
//   T_acq  = BME280 measurement  = 9,300 µs  (BME280_MEASURE_US)
//   T_conv = I2C config + read   = 1,000 µs  (2 × BME280_I2C_US)
//   Margin = safety gap          =   300 µs
//   T_sample                     = 10,600 µs  (BME280_SAMPLE_PERIOD_US)
//
// The wait_until_us() call at the end of each loop iteration holds
// the thread until the next scheduled firing time, preventing
// buffer overflows from immediate back-to-back acquisitions and
// correctly simulating the minimum safe inter-measurement interval
// imposed by the nRF52840 EasyDMA and I2C peripheral arbitration.
//
// One complete loop iteration: run all 8 sensors sequentially, then
// sleep until T_sample has elapsed from the start of this iteration.
// This gives each sensor exactly one acquisition per T_sample window.
// ============================================================
void sensor_sampling_loop()
    {
    while(!sim_done())
        {
        // Record the start of this acquisition round
        const double round_start = now_us();

        // Acquire from all 8 sensors in sequence.
        // Each call to run_sensor_acquisition() models the full
        // BME280 forced-mode cycle: I2C config → measure → DRDY
        // → I2C burst read → threshold check → packet enqueued.
        for(int i = 0; i < number_of_sensors; i++)
            run_sensor_acquisition(i + 1);

        // Enforce T_sample > T_acq + T_conv:
        // Sleep until the next scheduled acquisition round.
        // If the loop body took longer than BME280_SAMPLE_PERIOD_US
        // (which it will in simulation since the model is instantaneous),
        // wait_until_us() returns immediately and the next round
        // starts at the hardware-constrained boundary.
        wait_until_us(round_start + BME280Sensor::BME280_SAMPLE_PERIOD_US);
        }
    }

// ============================================================
// SECTION L: CHANNEL QUALITY THREAD
// Thread 1: draw new BER values for all sensors every slotframe
// ============================================================
void channel_quality_loop()
    {
    while(!sim_done())
        {
        ber_time = now_us();
        update_channel_quality();
        first_done++;
        wait_until_us(ber_time + SLOTFRAME_DUR_US);
        }
    }

// ============================================================
// SECTION M: MAIN — INITIALISATION AND THREAD LAUNCH
// ============================================================
int main()
    {
    wall_start = std::chrono::steady_clock::now();

    // Initialise all 9 nodes (coordinator + 8 sensors)
    for(int i = 0; i <= number_of_sensors; i++)
        {
        sensor_nodes[i].id           = i;
        sensor_nodes[i].mcu          = NRF_MCUDevice{};
        sensor_nodes[i].radio        = NRF_RadioDevice{};
        sensor_nodes[i].sensors      = BME280Sensor{};
        sensor_nodes[i].battery      = Battery{};
        sensor_nodes[i].mcu.mode     = NRF_PowerMode::SLEEP;
        sensor_nodes[i].radio.state  = NRF_RadioState::DISABLED;
        sensor_nodes[i].radio.current_ch = 11;
        }

    // Reset all per-sensor state
    for(int i = 0; i < number_of_sensors; i++)
        { tsch_sync[i]   = TschSyncState{};
          assoc_rec[i]   = AssocRecord{};
          csma_sensor[i].reset(); }

    // Reset global counters
    global_asn = 0; check_set = 0; first_done = 0;
    slotframe_count = 0; global_slot_count = 0;
    csma_eb.reset();
    fill(blacklist, blacklist + NO_OF_CHANNELS, 0);
    burst_events = 0; burst_packets_extra = 0; burst_capacity_miss = 0;
    realloc_count = 0; realloc_log.clear();
    assoc_req_sent_total  = 0; assoc_resp_recv_total  = 0;
    assoc_collision_total = 0; assoc_fail_lqi_total   = 0;
    disassoc_involuntary  = 0; disassoc_voluntary     = 0;

    // [CS1] Assign each sensor a random initial BE in [0,8]
    for(int i = 0; i < number_of_sensors; i++)
        { csma_sensor[i].min_be = rand_int(0, 8);
          csma_sensor[i].BE     = csma_sensor[i].min_be; }

    // Initialise per-sensor buffer sizes and event queue
    for(int i = 0; i < number_of_sensors; i++) max_buffer_size[i] = BUFFER_SIZE;
    while(!event_queue.empty()) event_queue.pop();
    events_sensor_drdy = 0; events_total = 0;

    init_schedule();
    update_channel_quality();
    for(int i = 1; i <= number_of_sensors; i++) run_sensor_acquisition(i);

    // Print startup banner
    cout << "╔══════════════════════════════════════════════════════════╗\n";
    cout << "║  nRF52840 IEEE 802.15.4-2020 TSCH — Star Topology       ║\n";
    cout << "╠══════════════════════════════════════════════════════════╣\n";
    cout << "║  CPU:     ARM Cortex-M4F @ 64 MHz, 256 KB RAM          ║\n";
    cout << "║  Radio:   nRF52840 integrated (250 kbps O-QPSK)        ║\n";
    cout << "║  Supply:  3.0 V (2×AA) via DC/DC converter             ║\n";
    cout << "║  Sensor:  BME280 T+H+P, ~8 ms acquisition, I2C 400 kHz ║\n";
    cout << "║  TX:      6.40 mA @ 0 dBm, RX: 6.53 mA                ║\n";
    cout << "║  Sleep:   3.16 µA System ON + RTC wakeup               ║\n";
    cout << "║  PLL:     40 µs fast ramp-up (MODECNF0.RU=1)           ║\n";
    cout << "║  Sens:    −100 dBm, max TX: +8 dBm                     ║\n";
    cout << "║  [AS] Association state machine (5 states)             ║\n";
    cout << "║  [CS] Per-sensor CSMA-CA in slot 0 (shared)            ║\n";
    cout << "║  [BU] Burst: up to " << BURST_MAX_PACKETS
         << " packets per slot                 ║\n";
    cout << "║  [RA] Realloc: every " << RESOURCE_ALLOC_PERIOD_SF
         << " slotframes (~2.7 s)          ║\n";
    cout << "║  [ED] Event-driven: BME280 DRDY → threshold check      ║\n";
    cout << "║  [PL] Log-Distance Path Loss: n=3.0, d=3–30 m          ║\n";
    cout << "╚══════════════════════════════════════════════════════════╝\n\n";

    cout << "Packet generation (event-driven, no Thread 0):\n"
         << "  Acquisition completes → BME280 DRDY interrupt (simulated)\n"
         << "  Threshold check: T>" << BME280_THRESH_TEMP_C
         << "°C or H>" << BME280_THRESH_HUM_PCT
         << "% or P>" << BME280_THRESH_P_HIGH
         << " or P<" << BME280_THRESH_P_LOW << " hPa\n"
         << "  → emergency packet (data_type=0) or normal packet (data_type=3)\n"
         << "  Payload = " << PAYLOAD_HEADER_BYTES << " bytes (SensorPayload, no padding)\n\n";

    cout << "Path loss model per sensor:\n"
         << "  Model: PL(d) = " << PL_REF_DB << " + 10×"
         << PL_EXPONENT << "×log10(d/" << PL_REF_DIST_M << "m) dB\n"
         << "  Fading: Gaussian σ=" << PL_FADING_STD << " dB per slotframe\n";
    for(int i = 0; i < number_of_sensors; i++)
        {
        const double d   = SENSOR_DIST_M[i];
        const double pl  = path_loss_db(d);
        const double prx = rx_power_dbm(d);
        const double ber = rx_power_to_ber(prx);
        cout << "  S" << i << ": d=" << fixed << setprecision(0) << d << " m"
             << "  PL=" << setprecision(1) << pl << " dB"
             << "  P_rx=" << setprecision(1) << prx << " dBm"
             << "  BER≈" << scientific << setprecision(2) << ber << "\n";
        }
    cout << defaultfloat << "\n";

    cout << "Association states:\n"
         << "  SCANNING → JOINING (on EB received)\n"
         << "  JOINING → REQUESTING (on CSMA-CA win in slot 0)\n"
         << "  REQUESTING → ASSOCIATED (on Association Response)\n"
         << "  ASSOCIATED → DISASSOCIATED (beacon loss ×"
         << aMaxLostBeacons << " or battery < 5%)\n"
         << "  DISASSOCIATED → SCANNING (retry next EB)\n\n";

    cout << "CSMA-CA in slot 0:\n"
         << "  Slot 0 = EB broadcast + association requests (shared)\n"
         << "  Slots 1–8 = dedicated per-sensor (no contention)\n"
         << "  CW=2, BE range [" << MAC_MIN_BE << "," << MAC_MAX_BE
         << "], max backoffs=" << MAC_MAX_CSMA_BACKOFFS << "\n"
         << "  Backoff unit = " << aUnitBackoffPeriod_us << " µs\n\n";

    cout << "Per-sensor random initial BE (0–8):\n";
    for(int i = 0; i < number_of_sensors; i++)
        { const int be = csma_sensor[i].min_be;
          const int sl = (1 << be) - 1;
          cout << "  S" << i << ": BE=" << be
               << "  range 0–" << sl << " slots"
               << "  max=" << fixed << setprecision(1)
               << sl * aUnitBackoffPeriod_us / 1000.0 << " ms\n"; }

    cout << "\nInitial schedule:\n";
    for(int i = 0; i < num_links; i++)
        { const TschLink& lk = tsch_link_table[i];
          cout << "  Slot " << lk.timeslot
               << " | CH"   << lk.phy_channel
               << " (" << 2405+5*(lk.phy_channel-11) << " MHz)"
               << " | FREQ_REG=" << lk.freq_reg
               << " | " << (lk.sensor_id<0 ? "[EB/SHARED]"
                            : "[S"+to_string(lk.sensor_id)+"]") << "\n"; }

    cout << "\nSim: " << SIM_TIME_S << " s | "
         << SLOTFRAME_SIZE << "×" << macTsTimeslotLength_us/1000.0
         << " ms slotframe | " << number_of_sensors << " sensors\n\n";

    // Launch THREE OpenMP threads:
    //   Thread 0 — sensor_sampling_loop()   continuous BME280 acquisition
    //   Thread 1 — channel_quality_loop()   BER/LQI update every slotframe
    //   Thread 2 — tsch_slot_loop()         TSCH MAC slot execution
    omp_set_num_threads(3);
    #pragma omp parallel
    {
        #pragma omp for schedule(static, 1)
        for(int i = 0; i < 3; i++)
            {
            if(i == 0) sensor_sampling_loop();
            if(i == 1) channel_quality_loop();
            if(i == 2) tsch_slot_loop();
            }
    }

    cout << "\nSimulation complete.\n";
    return 0;
    }
