#ifndef NRF52840_TSCH_STAR_H
#define NRF52840_TSCH_STAR_H

// ============================================================
// IEEE 802.15.4-2020 TSCH MAC — Star Topology Simulation
// Hardware: nRF52840 SoC + BME280 sensor + 2×AA battery
//
// Architecture:
//   nRF52840 SoC — ARM Cortex-M4F CPU and IEEE 802.15.4 radio
//   share the same 3.0 V supply rail.  EasyDMA moves packets
//   from RAM to the radio in ~4 µs.  BME280 single-chip T+H+P
//   sensor communicates via I2C at 400 kHz.
//
// Simulation features:
//   [AS]  Association state machine (5 states, CSMA-CA join)
//   [CS]  Per-sensor CSMA-CA in slot 0 (shared link)
//   [BU]  Burst multi-packet transmission per slot
//   [RA]  Periodic dynamic resource reallocation
//   [ED]  Event-driven packet generation (BME280 DRDY hook)
//   [PL]  Log-Distance Path Loss interference model per sensor
// ============================================================

#include <vector>
#include <queue>
#include <array>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <chrono>
#include <fstream>
#include <sstream>
#include <random>
#include <algorithm>
#include <mutex>
#include <cstring>
#include <ctime>
#include <omp.h>
#include <boost/random/mersenne_twister.hpp>
#include <boost/random/uniform_int_distribution.hpp>

using namespace std;
using namespace boost;

// ============================================================
// SECTION 1: nRF52840 RADIO HARDWARE CONSTANTS
//            Source: nRF52840 Product Specification v1.11
// ============================================================

// Supply: 3.0 V from 2×AA via internal DC/DC.  All current
// figures are at the supply pin, so no LDO correction needed.
constexpr double NRF_VDD_V             = 3.0;
constexpr double NRF_VREG_V            = 3.3;   // Internal regulated rail

// Radio current — IEEE 802.15.4 mode, 250 kbit/s, DC/DC enabled
constexpr double NRF_I_RX_mA          = 6.53;   // IRADIO_RX2 (mA)
constexpr double NRF_I_TX_0DBM_mA     = 6.40;   // IRADIO_TX5 @ 0 dBm (mA)
constexpr double NRF_I_TX_8DBM_mA     = 16.40;  // IRADIO_TX0 @ +8 dBm (mA)
constexpr double NRF_I_TX_N20DBM_mA   = 3.83;   // IRADIO_TX2 @ −20 dBm (mA)
constexpr double NRF_I_RADIO_OFF_uA   = 400.0;  // ACTIVATED state (µA)
constexpr double NRF_I_SYSTEM_ON_uA   = 3.16;   // System ON, full RAM, RTC (µA)
constexpr double NRF_I_SYSTEM_OFF_uA  = 0.40;   // System OFF (µA)

// Energy per microsecond (J/µs) at 3.0 V
constexpr double NRF_E_RADIO_RX  = NRF_I_RX_mA       * 1e-3 * NRF_VDD_V * 1e-6;
constexpr double NRF_E_RADIO_TX  = NRF_I_TX_0DBM_mA  * 1e-3 * NRF_VDD_V * 1e-6;
constexpr double NRF_E_RADIO_OFF = NRF_I_RADIO_OFF_uA * 1e-6 * NRF_VDD_V * 1e-6;
constexpr double NRF_E_SYSTEM_ON = NRF_I_SYSTEM_ON_uA * 1e-6 * NRF_VDD_V * 1e-6;

// EasyDMA — copies packets from RAM to radio at 32 MHz via AHB.
// 127 bytes ≈ 4 µs.  Register writes at 64 MHz ≈ 0.016 µs each.
constexpr double NRF_DMA_CLK_MHZ     = 32.0;
constexpr double NRF_DMA_US_PER_BYTE = 1.0 / (NRF_DMA_CLK_MHZ * 8.0);
constexpr double NRF_DMA_SETUP_US    = 2.0;
constexpr double NRF_REG_WRITE_US    = 0.016;
constexpr double NRF_CHANNEL_SET_US  = NRF_REG_WRITE_US;

// Radio ramp-up (PS §6.20.15.8).  Fast mode (MODECNF0.RU=1):
// TXEN/RXEN → READY in 40 µs instead of 130 µs.
constexpr double NRF_RAMPUP_US      = 40.0;
constexpr double NRF_RAMPUP_STD_US  = 130.0;
constexpr double NRF_TX_DISABLE_US  = 21.0;
constexpr double NRF_RX_DISABLE_US  = 0.5;
constexpr double NRF_TURNAROUND_US  = 40.0;

// CCA — CCAIDLE/CCABUSY asserts 128 µs after CCASTART
constexpr double NRF_CCA_DURATION_US = 128.0;
constexpr double NRF_RSSI_SETTLE_US  = 15.0;

// RSSI: dBm = NRF_RSSI_OFFSET + raw × NRF_RSSI_SCALE  (PS §6.20.15.11)
constexpr int    NRF_RSSI_OFFSET       = -92;
constexpr int    NRF_RSSI_SCALE        = 4;
constexpr int    NRF_CCA_THRESHOLD_DBM = -77;

// Link budget
constexpr double NRF_SENSITIVITY_DBM  = -100.0;
constexpr int    NRF_TX_POWER_DBM     = 0;
constexpr int    NRF_TX_POWER_MAX_DBM = 8;

inline double nrf_tx_prep_us(int n)
    { return NRF_DMA_SETUP_US + n * NRF_DMA_US_PER_BYTE + NRF_RAMPUP_US; }

inline double nrf_dma_read_us(int n) { return NRF_DMA_SETUP_US + n * NRF_DMA_US_PER_BYTE; }
inline double nrf_dma_load_us(int n) { return nrf_dma_read_us(n); }

// ============================================================
// SECTION 2: IEEE 802.15.4 PHY FRAME CONSTANTS
//            Source: IEEE 802.15.4-2020 §16
// ============================================================

constexpr int    PHY_SHR_BYTES      = 5;    // Preamble (4B) + SFD (1B)
constexpr int    PHY_PHR_BYTES      = 1;    // Length field
constexpr int    PHY_FCS_BYTES      = 2;    // CRC-16 (hardware)
constexpr int    PHY_MAX_PSDU       = 127;
constexpr int    PHY_MAX_PAYLOAD    = PHY_MAX_PSDU - PHY_FCS_BYTES; // 125 bytes
constexpr int    PHY_OVERHEAD_BYTES = PHY_SHR_BYTES + PHY_PHR_BYTES;
constexpr double PHY_OVERHEAD_TX_US = PHY_OVERHEAD_BYTES * 32.0;
constexpr int    PHY_ACK_BYTES      = PHY_SHR_BYTES + PHY_PHR_BYTES + 2 + 1 + PHY_FCS_BYTES;
constexpr double PHY_ACK_TX_US      = PHY_ACK_BYTES * 32.0;

constexpr int    NRF_TX_BUF_SIZE    = PHY_MAX_PSDU;
constexpr int    NRF_RX_BUF_SIZE    = PHY_MAX_PSDU;

inline constexpr double bytes_to_us(int n) { return n * 32.0; }

// Association command frames (IEEE 802.15.4-2020 §7.5.3)
constexpr int    ASSOC_REQ_PSDU   = 10;
constexpr double ASSOC_REQ_TX_US  = bytes_to_us(PHY_SHR_BYTES+PHY_PHR_BYTES+ASSOC_REQ_PSDU);
constexpr int    ASSOC_RESP_PSDU  = 16;
constexpr double ASSOC_RESP_TX_US = bytes_to_us(PHY_SHR_BYTES+PHY_PHR_BYTES+ASSOC_RESP_PSDU);
constexpr int    DISASSOC_PSDU    = 14;
constexpr double DISASSOC_TX_US   = bytes_to_us(PHY_SHR_BYTES+PHY_PHR_BYTES+DISASSOC_PSDU);

// ============================================================
// SECTION 3: TSCH MAC PIB
//            Source: IEEE 802.15.4-2020 Tables 8-80, 8-82, 8-83
// ============================================================

constexpr double SYMBOL_RATE_US         = 16.0;
constexpr double aTurnaroundTime_us     = 12.0 * SYMBOL_RATE_US; // 192 µs
constexpr double aCcaTime_us            = 8.0  * SYMBOL_RATE_US; // 128 µs
constexpr double aUnitBackoffPeriod_us  = aTurnaroundTime_us + aCcaTime_us; // 320 µs

constexpr double macTsCCAOffset_us      = 1800.0;
constexpr double macTsCCA_us            = 128.0;
constexpr double macTsTxOffset_us       = 2120.0;
constexpr double macTsRxOffset_us       = 1120.0;
constexpr double macTsRxWait_us         = 2200.0;
constexpr double macTsTxAckDelay_us     = 1000.0;
constexpr double macTsAckWait_us        = 400.0;
constexpr double macTsRxAckDelay_us     = 800.0;
constexpr double macTsRxTx_us           = aTurnaroundTime_us;
constexpr double macTsMaxAck_us         = PHY_ACK_TX_US;
constexpr double macTsMaxTx_us          = PHY_OVERHEAD_TX_US + PHY_MAX_PSDU * 32.0;
constexpr double macTsTimeslotLength_us = 10000.0; // 10 ms

constexpr int  MAC_MAX_BE              = 8;
constexpr int  MAC_MIN_BE              = 3;
constexpr int  MAC_MAX_CSMA_BACKOFFS   = 4;
constexpr int  MAC_MAX_FRAME_RETRIES   = 3;
constexpr int  MAC_EB_PERIOD           = 10;
constexpr int  MAC_TSCH_TEMPLATE_ID    = 0;
constexpr int  MAC_JOIN_METRIC_COORD   = 0;
constexpr int  MAC_JOIN_METRIC_SENSOR  = 1;
constexpr int  aMaxLostBeacons         = 4;

// ============================================================
// SECTION 4:
// SECTION 4a: STAR NETWORK PARAMETERS
// ============================================================

constexpr int    number_of_sensors  = 20;
constexpr int    NO_OF_CHANNELS     = 16;
constexpr int    HOPPING_SEQ_LEN    = 16;
// One dedicated slot per sensor + one shared EB slot.
// This value derives automatically — never edit it manually.
constexpr int    SLOTFRAME_SIZE     = number_of_sensors + 1;
constexpr int    SLOTFRAME_HANDLE   = 0;
constexpr int    EB_SLOT            = 0;
constexpr int    SENSOR_SLOT_BASE   = 1;
constexpr double SLOTFRAME_DUR_US   = SLOTFRAME_SIZE * macTsTimeslotLength_us; // 90 ms
constexpr double SIM_TIME_S         = 120.0;
constexpr int    BUFFER_SIZE        = 10;
constexpr int    MAX_FRAME_BYTES    = PHY_MAX_PSDU;
constexpr int    MAX_PAYLOAD_BYTES  = PHY_MAX_PAYLOAD;
// Enhanced Beacon on-air size.
// The EB carries a TschSlotframeLinkIE with (1 + number_of_sensors) link entries.
//   MHR + fixed IEs (Sync, Timeslot, ChHop):  ~23 bytes
//   Each TschLinkIEEntry (compact):             4 bytes
//     timeslot (1B) + channel_offset (1B) + link_options (1B) + padding (1B)
//     Valid because SLOTFRAME_SIZE < 256 and NO_OF_CHANNELS < 256.
//   IE headers and padding:                    ~10 bytes
//
// Verification:
//   n= 8 sensors: 23 + 9×4 + 10 =  69 bytes  (within 125-byte PSDU payload limit)
//   n=20 sensors: 23 + 21×4 + 10 = 117 bytes  (within 125-byte PSDU payload limit)
constexpr int EB_SIZE_BYTES = 23 + (1 + number_of_sensors) * 4 + 10;
// Packet lifetime: 200 ms.
// With T_sample = T_acq (~97 pkts/s) and delivery rate ~11 pkts/s,
// the queue fills in ~116 ms.  A packet at the back of a full queue
// waits up to 10 × 90 ms = 900 ms before delivery — far beyond 200 ms.
// This causes realistic lifetime-expiry drops.
constexpr double PACKET_LIFETIME_US = 200000.0; // 200 ms

// ============================================================
// SECTION 4b: BURST TRANSMISSION  [BU1-BU4]
//
// nRF52840 burst turnaround between consecutive exchanges:
//   AHB read (ACK status) = 0.016 µs
//   TXEN + fast PLL ramp  = 40.0  µs
//   Total                 = ~40   µs
// ============================================================

constexpr int    BURST_MAX_PACKETS   = 4;
constexpr double BURST_GUARD_US      = 300.0;
constexpr double BURST_TURNAROUND_US = NRF_REG_WRITE_US + NRF_RAMPUP_US;

int burst_events        = 0;
int burst_packets_extra = 0;
int burst_capacity_miss = 0;

// ============================================================
// SECTION 4c: PERIODIC RESOURCE REALLOCATION  [RA1-RA5]
// ============================================================

constexpr int RESOURCE_ALLOC_PERIOD_SF = 30;

struct SensorChStats
    {
    int    success[HOPPING_SEQ_LEN]  = {};
    int    attempts[HOPPING_SEQ_LEN] = {};
    int    current_ch_offset         = 0;
    int    current_slot              = 0;
    double ema_lqi                   = 0.0;
    };

struct ReallocEvent
    {
    int    event_num;
    int    slotframe;
    int    sensor_id;
    int    old_slot,      new_slot;
    int    old_ch_offset, new_ch_offset;
    int    old_phy_ch,    new_phy_ch;
    double delivery_rate;
    };

SensorChStats        ra_stats[number_of_sensors];
vector<ReallocEvent> realloc_log;
mutex                realloc_mutex;
int                  realloc_count = 0;

// ============================================================
// SECTION 4d: ASSOCIATION STATE MACHINE  [AS1]
// ============================================================

enum class AssocState : uint8_t
    { SCANNING=0, JOINING=1, REQUESTING=2, ASSOCIATED=3, DISASSOCIATED=4 };

struct AssocRecord
    {
    AssocState state            = AssocState::SCANNING;
    uint16_t   short_addr       = 0xFFFF;
    uint16_t   pan_id           = 0x0001;
    int        req_attempts     = 0;
    bool       resp_received    = false;
    bool       disassoc_sent    = false;
    double     assoc_time_us    = 0.0;
    double     disassoc_time_us = 0.0;
    int        total_assoc      = 0;

    void on_eb_received()
        { if(state==AssocState::SCANNING||state==AssocState::DISASSOCIATED)
            { state=AssocState::JOINING; req_attempts=0;
              resp_received=false; disassoc_sent=false; } }

    void on_assoc_response(uint16_t addr)
        { state=AssocState::ASSOCIATED; short_addr=addr;
          resp_received=true; total_assoc++; }

    void on_beacon_loss()
        { if(state==AssocState::ASSOCIATED||state==AssocState::REQUESTING)
            { state=AssocState::DISASSOCIATED; short_addr=0xFFFF; } }

    void on_disassoc_sent()
        { state=AssocState::DISASSOCIATED; disassoc_sent=true; short_addr=0xFFFF; }

    bool is_associated() const { return state==AssocState::ASSOCIATED; }
    bool needs_assoc()   const { return state==AssocState::JOINING
                                     ||state==AssocState::REQUESTING; }
    };

AssocRecord assoc_rec[number_of_sensors];
int assoc_req_sent_total  = 0;
int assoc_resp_recv_total = 0;
int assoc_collision_total = 0;
int assoc_fail_lqi_total  = 0;
int disassoc_involuntary  = 0;
int disassoc_voluntary    = 0;
mutex assoc_mutex;

// ============================================================
// SECTION 4e: EVENT-DRIVEN PACKET GENERATION  [ED1-ED4]
//
// Replaces the asynchronous packet_generator() thread entirely.
// Packet generation is hooked directly into the BME280 DRDY
// hardware interrupt at the end of run_sensor_acquisition().
//
// On real hardware:
//   1. BME280 asserts DRDY pin when measurement completes.
//   2. nRF52840 GPIOTE routes edge to EGU → CPU interrupt.
//   3. ISR reads sensor data, applies threshold check, enqueues.
//
// In simulation:
//   [ED1] SimEvent: { fire_us, type, sensor_id }
//   [ED2] event_queue: min-heap ordered by fire_us
//   [ED3] SENSOR_DRDY: pushed by run_sensor_acquisition() the
//         instant bme.reading.valid becomes true.  The handler
//         applies the threshold check and calls either
//         packet_generation_emg() (emergency) or
//         packet_generation() (normal).
//   [ED4] No Thread 0.  No Poisson math.  One packet per DRDY.
//
// process_due_events() is called at each slot boundary.
// ============================================================

enum class EventType : uint8_t
    { SENSOR_DRDY }; // BME280 data-ready: threshold check → normal or emergency

struct SimEvent
    {
    double    fire_us;
    EventType type;
    int       sensor_id;
    bool operator>(const SimEvent& o) const { return fire_us > o.fire_us; }
    };

using EventQueue = priority_queue<SimEvent, vector<SimEvent>, greater<SimEvent>>;
EventQueue event_queue; // Used only from tsch_slot_loop() — no mutex

int events_sensor_drdy = 0;
int events_total       = 0;

// ============================================================
// SECTION 5: nRF52840 ARM CORTEX-M4F MCU MODEL
//            Source: nRF52840 PS v1.11 — Electrical Specification
//
//   ACTIVE    — CPU at 64 MHz, all peripherals on   (3.3 mA)
//   LOW_POWER — CPU halted, ACTIVATED state          (400 µA)
//   SLEEP     — System ON, full RAM, RTC wakeup     (3.16 µA)
//   OFF       — System OFF, no RAM                   (0.40 µA)
//
// nrf_mcu_transition() bills energy at the CURRENT mode rate
// for dur_us, then switches to new_mode.
// ============================================================

constexpr double NRF_MCU_CLK_MHZ     = 64.0;
constexpr double NRF_I_ACTIVE_mA     = 3.3;   // ICPU0 (mA)
constexpr double NRF_I_LOW_POWER_uA  = 400.0; // ACTIVATED, CPU off (µA)
constexpr double NRF_I_SLEEP_uA      = 3.16;  // System ON, RTC (µA)
constexpr double NRF_I_OFF_uA        = 0.40;  // System OFF (µA)
constexpr double NRF_MCU_WAKEUP_US   = 4.0;   // RTC → ACTIVE (µs)
constexpr double NRF_ENCODE_US       = 50.0;  // Payload encode at 64 MHz (µs)
constexpr double NRF_SLOT_SETUP_US   = 10.0;  // Slot-start ISR overhead (µs)

constexpr double NRF_MCU_E_ACTIVE    = NRF_I_ACTIVE_mA    * 1e-3 * NRF_VDD_V * 1e-6;
constexpr double NRF_MCU_E_LOW_POWER = NRF_I_LOW_POWER_uA * 1e-6 * NRF_VDD_V * 1e-6;
constexpr double NRF_MCU_E_SLEEP     = NRF_I_SLEEP_uA     * 1e-6 * NRF_VDD_V * 1e-6;
constexpr double NRF_MCU_E_OFF       = NRF_I_OFF_uA       * 1e-6 * NRF_VDD_V * 1e-6;

enum class NRF_PowerMode : uint8_t { ACTIVE=0, LOW_POWER=1, SLEEP=2, OFF=3 };

struct NRF_MCUDevice
    {
    NRF_PowerMode mode      = NRF_PowerMode::SLEEP;
    double        energy_J  = 0.0;
    uint32_t      wakeups   = 0;
    double        active_us = 0.0;
    double        sleep_us  = 0.0;
    double        dma_bytes = 0.0;
    };

inline double nrf_mcu_energy_rate(NRF_PowerMode m)
    { switch(m)
        { case NRF_PowerMode::ACTIVE:    return NRF_MCU_E_ACTIVE;
          case NRF_PowerMode::LOW_POWER: return NRF_MCU_E_LOW_POWER;
          case NRF_PowerMode::SLEEP:     return NRF_MCU_E_SLEEP;
          case NRF_PowerMode::OFF:       return NRF_MCU_E_OFF;
          default:                       return NRF_MCU_E_SLEEP; } }

inline void nrf_mcu_transition(NRF_MCUDevice& mcu, NRF_PowerMode nm, double dur_us)
    { if(dur_us>0.0)
        { mcu.energy_J += nrf_mcu_energy_rate(mcu.mode)*dur_us;
          if(mcu.mode==NRF_PowerMode::ACTIVE) mcu.active_us+=dur_us;
          if(mcu.mode==NRF_PowerMode::SLEEP)  mcu.sleep_us +=dur_us; }
      mcu.mode=nm; }

inline double nrf_mcu_wakeup(NRF_MCUDevice& mcu, double t_now)
    { mcu.wakeups++;
      nrf_mcu_transition(mcu,NRF_PowerMode::ACTIVE,NRF_MCU_WAKEUP_US);
      return t_now+NRF_MCU_WAKEUP_US; }

// ============================================================
// SECTION 6: BOSCH BME280 ENVIRONMENTAL SENSOR
//            Source: BME280 datasheet (BST-BME280-DS002)
//
// Forced mode: one-shot T+H+P measurement triggered by CPU.
// CPU enters LOW_POWER for the entire measurement, then wakes
// on DRDY interrupt to read all results via I2C burst read.
//
// DYNAMIC MEASUREMENT TIME (BME280 datasheet §9.1):
//
//   t_measure = 1.25
//             + 2.3  × osrs_T            (temperature)
//             + 2.3  × osrs_P + 0.575    (pressure)
//             + 2.3  × osrs_H + 0.575    (humidity)
//             (ms, with osrs_x = oversampling multiplier)
//
//   At osrs = 1 (oversampling ×1):
//   t = 1.25 + 2.3 + 2.875 + 2.875 = 9.3 ms
//
// This replaces the old hardcoded 3 × 2000 µs per-channel
// sequence with one unified LOW_POWER interval.
//
// EMERGENCY THRESHOLDS:
//   If the reading exceeds any threshold, the DRDY handler
//   calls packet_generation_emg() (data_type=0) instead of
//   packet_generation() (data_type=3).
// ============================================================

constexpr double BME280_VDD_V        = NRF_VDD_V;
constexpr double BME280_I_ACTIVE_mA  = 3.6;    // Forced mode (mA)
constexpr double BME280_I_SLEEP_uA   = 0.1;    // Sleep mode (µA)
constexpr double BME280_E_ACTIVE     = BME280_I_ACTIVE_mA * 1e-3 * BME280_VDD_V * 1e-6;
constexpr double BME280_E_SLEEP      = BME280_I_SLEEP_uA  * 1e-6 * BME280_VDD_V * 1e-6;
constexpr double BME280_I2C_US       = 500.0;  // I2C config + burst-read overhead (µs)

// Oversampling settings for each BME280 channel.
// Valid values: 0 (skip), 1, 2, 4, 8, 16  (BME280 datasheet Table 4)
//   0  → channel skipped (output set to 0x80000)
//   1  → oversampling ×1  (lowest noise reduction, fastest)
//   2  → oversampling ×2
//   4  → oversampling ×4
//   8  → oversampling ×8
//   16 → oversampling ×16 (highest noise reduction, slowest)
constexpr int BME280_OSRS_T = 1;    // x_T: temperature oversampling
constexpr int BME280_OSRS_P = 1;    // x_P: pressure oversampling
constexpr int BME280_OSRS_H = 1;    // x_H: humidity oversampling

// Maximum measurement time from BME280 datasheet §9.1:
//
//   t_measure = 1.25
//             + 2.3 × x_T
//             + 2.3 × x_P + 0.575
//             + 2.3 × x_H + 0.575   (ms)
//
// where x_T, x_P, x_H are the oversampling multipliers above.
// If a channel osrs = 0 (skipped), its term contributes 0 ms.
constexpr double BME280_T_MEASURE_MS =
      1.25
    + (BME280_OSRS_T > 0 ? 2.3 * BME280_OSRS_T             : 0.0)  // temperature
    + (BME280_OSRS_P > 0 ? 2.3 * BME280_OSRS_P + 0.575     : 0.0)  // pressure
    + (BME280_OSRS_H > 0 ? 2.3 * BME280_OSRS_H + 0.575     : 0.0); // humidity

constexpr double BME280_MEASURE_US   = BME280_T_MEASURE_MS * 1000.0;

// Emergency thresholds for the DRDY handler
constexpr float BME280_THRESH_TEMP_C  = 45.0f;   // Temperature alarm (°C)
constexpr float BME280_THRESH_HUM_PCT = 85.0f;   // Humidity alarm (%RH)
constexpr float BME280_THRESH_P_HIGH  = 1040.0f; // High pressure alarm (hPa)
constexpr float BME280_THRESH_P_LOW   = 980.0f;  // Low pressure alarm (hPa)

enum class SensorState : uint8_t { SLEEP=0, WARMUP=1, CONVERTING=2, READY=3 };

struct SensorReading
    { float temperature_C=25.0f; float humidity_pct=50.0f;
      float pressure_hPa=1013.25f; uint32_t timestamp_ms=0; bool valid=false; };

struct BME280Sensor
    {
    SensorState   state_th    = SensorState::SLEEP;
    SensorState   state_p     = SensorState::SLEEP;
    double        energy_J    = 0.0;
    SensorReading reading;
    uint32_t      acq_count   = 0;
    double        last_acq_us = 0.0;

    // Hardware constraint: T_sample > T_acq + T_conv
    //
    //   T_acq  = BME280 measurement time (datasheet §9.1, osrs=1):
    //            1.25 + 2.3 + 2.875 + 2.875 = 9.3 ms = BME280_MEASURE_US
    //
    //   T_conv = I2C communication time (config write + burst read):
    //            2 × BME280_I2C_US = 2 × 500 µs = 1,000 µs
    //
    //   T_acq + T_conv = 9,300 + 1,000 = 10,300 µs
    //
    //   T_sample is set strictly greater than T_acq + T_conv.
    //   A 300 µs margin satisfies the nRF52840 hardware rule that
    //   the next GPIOTE trigger must not fire before the previous
    //   EasyDMA read of the BME280 result registers is complete.
    //   This prevents DMA contention on the I2C bus and models the
    //   minimum safe inter-measurement interval on real hardware.
    //
    //   T_sample = 10,300 + 300 = 10,600 µs
    static constexpr double BME280_SAMPLE_PERIOD_US = BME280_MEASURE_US
                                                    + 2.0 * BME280_I2C_US
                                                    + 300.0; // 10,600 µs
    };

// Returns true if any reading exceeds an emergency threshold
inline bool bme280_is_emergency(const SensorReading& r)
    { return r.temperature_C > BME280_THRESH_TEMP_C
          || r.humidity_pct  > BME280_THRESH_HUM_PCT
          || r.pressure_hPa  > BME280_THRESH_P_HIGH
          || r.pressure_hPa  < BME280_THRESH_P_LOW; }

// ============================================================
// SECTION 7: BATTERY MODEL
//            2×AA alkaline = 3.0 V, 2.0 Ah = 21,600 J
//            All subsystems share the 3.0 V rail (SoC design).
// ============================================================

constexpr double BATTERY_VDD_V       = NRF_VDD_V;
constexpr double BATTERY_CAPACITY_Ah = 2.0;
constexpr double BATTERY_CAPACITY_J  = BATTERY_CAPACITY_Ah * 3600.0 * BATTERY_VDD_V;

struct Battery
    {
    double remaining_J   = BATTERY_CAPACITY_J;
    double initial_J     = BATTERY_CAPACITY_J;
    double voltage_V     = BATTERY_VDD_V;
    double total_drawn_J = 0.0;
    bool   depleted      = false;

    void drain(double comp_J, double comp_vdd)
        { const double bj = comp_J * (comp_vdd / BATTERY_VDD_V);
          remaining_J   -= bj; total_drawn_J += bj;
          if(remaining_J <= 0.0) { remaining_J=0.0; depleted=true; } }

    double lifetime_s(double r) const { return (r>0.0)?initial_J/r:1e9; }
    double lifetime_s() const
        { const double r = (total_drawn_J>0.0&&SIM_TIME_S>0.0)
                           ? total_drawn_J/SIM_TIME_S : 0.0;
          return lifetime_s(r); }
    double soc_pct() const { return 100.0*remaining_J/initial_J; }
    };

// ============================================================
// SECTION 8: nRF52840 RADIO STATE MACHINE
//            Source: nRF52840 PS §6.20
//
// DISABLED / STANDBY: 400 µA
// RXRU / RXIDLE / RX: 6.53 mA
// TXRU / TX_PREAMBLE / TX_FRAME / TX_ACK: 6.40 mA
// ============================================================

enum class NRF_RadioState : uint8_t
    {
    DISABLED    = 0,  // HFCLK on, RF off      (400 µA)
    STANDBY     = 1,  // Oscillator on, PLL off (400 µA)
    RXRU        = 2,  // RX ramp-up            (6.53 mA)
    RXIDLE      = 3,  // Listening             (6.53 mA)
    RX          = 4,  // Receiving             (6.53 mA)
    TXRU        = 5,  // TX ramp-up            (6.40 mA)
    TX_PREAMBLE = 6,  // Transmitting SHR      (6.40 mA)
    TX_FRAME    = 7,  // Transmitting PSDU     (6.40 mA)
    TX_ACK      = 8   // Hardware auto-ACK     (6.40 mA)
    };

struct NRF_RadioDevice
    {
    NRF_RadioState state         = NRF_RadioState::DISABLED;
    double         energy_J      = 0.0;
    int            current_ch    = 11;
    bool           pll_locked    = false;
    double         rxen_ready_us = 0.0;
    bool           rssi_valid    = false;
    uint8_t        rssi_raw      = 0;
    int8_t         rssi_dbm      = -128;
    int            tx_buf_bytes  = 0;
    int            rx_buf_bytes  = 0;
    int            seq_num       = 0;
    };

// ============================================================
// SECTION 9: SENSOR NODE
//   sensor_nodes[0]   = coordinator
//   sensor_nodes[1–8] = sensors
// ============================================================

struct SensorNode
    {
    int             id      = -1;
    NRF_MCUDevice   mcu;
    NRF_RadioDevice radio;
    BME280Sensor    sensors;
    Battery         battery;
    double          energy_this_second_J = 0.0;

    double total_energy_J() const
        { return mcu.energy_J+radio.energy_J+sensors.energy_J; }
    double lifetime_s() const
        { if(battery.total_drawn_J<=0.0||SIM_TIME_S<=0.0) return 1e9;
          return battery.initial_J/(battery.total_drawn_J/SIM_TIME_S); }
    double soc_pct() const { return battery.soc_pct(); }
    };

// ============================================================
// SECTION 10: SENSOR DATA PAYLOAD
//
// Packet size = PAYLOAD_HEADER_BYTES = 20 bytes.
// No dummy padding — each frame carries exactly the structured
// sensor reading produced by the BME280 acquisition.
// PSDU = PAYLOAD_HEADER_BYTES + PHY_FCS_BYTES = 22 bytes.
// On-air: 6 + 22 = 28 bytes × 32 µs = 896 µs (vs 4256 µs).
// ============================================================

constexpr int PAYLOAD_HEADER_BYTES = 20;
constexpr int PAYLOAD_APP_BYTES    = MAX_PAYLOAD_BYTES - PAYLOAD_HEADER_BYTES;

struct SensorPayload
    {
    uint8_t  node_id     = 0;   // Sensor index (1–8)
    uint8_t  seq_num     = 0;   // Frame sequence number
    uint8_t  data_type   = 3;   // 0=emergency, 3=normal
    uint8_t  flags       = 0;   // Bit 0/1/2 = T/H/P valid
    uint32_t timestamp   = 0;   // Slot count at creation
    int16_t  temperature = 0;   // °C × 100
    uint16_t humidity    = 0;   // %RH × 100
    uint8_t  pressure[3] = {};  // hPa × 100, 24-bit big-endian
    uint16_t mcu_voltage = 0;   // mV (3000)
    uint8_t  battery_soc = 0;   // SOC × 2
    int8_t   rssi_raw    = 0;   // RSSI at TX
    uint8_t  lqi         = 0;   // Filled by receiver
    };

inline SensorPayload encode_payload(const SensorNode& node, int dt, uint32_t slot)
    {
    SensorPayload p;
    p.node_id     = static_cast<uint8_t>(node.id);
    p.seq_num     = static_cast<uint8_t>(node.radio.seq_num & 0xFF);
    p.data_type   = static_cast<uint8_t>(dt);
    p.flags       = node.sensors.reading.valid ? 0x07 : 0x00;
    p.timestamp   = slot;
    p.temperature = static_cast<int16_t>(node.sensors.reading.temperature_C * 100.0f);
    p.humidity    = static_cast<uint16_t>(node.sensors.reading.humidity_pct  * 100.0f);
    uint32_t pr   = static_cast<uint32_t>(node.sensors.reading.pressure_hPa * 100.0f);
    p.pressure[0] = (pr>>16)&0xFF; p.pressure[1]=(pr>>8)&0xFF; p.pressure[2]=pr&0xFF;
    p.mcu_voltage = static_cast<uint16_t>(NRF_VDD_V * 1000.0);
    p.battery_soc = static_cast<uint8_t>(min(255.0, node.battery.soc_pct()*2.0));
    p.rssi_raw    = node.radio.rssi_raw;
    p.lqi         = 0;
    return p;
    }

// ============================================================
// SECTION 11: LQI, CCA, CHANNEL HOPPING, AND PATH LOSS MODEL
//
// [PL] LOG-DISTANCE PATH LOSS INTERFERENCE MODEL
//
// Each sensor has a fixed simulated distance from the coordinator.
// Received signal power is computed with the log-distance formula:
//
//   PL(d) = PL(d0) + 10 × n × log10(d / d0)   (dB)
//   P_rx  = P_tx − PL(d) + σ_fading            (dBm)
//
// Parameters:
//   PL(d0) = 40 dB   (reference path loss at d0 = 1 m)
//   n      = 3.0     (exponent: indoor/industrial with obstacles)
//   σ      = 1 dB    (Gaussian short-term fading, applied each slotframe)
//   P_tx   = 0 dBm   (nRF52840 default TX power)
//
// BER from received power:
//   SNR = 10^((P_rx − noise_floor) / 10)
//   BER = 0.5 × erfc( sqrt(SNR) )
//   Clamped to [0.0, BER_MAX]
//
// update_channel_quality() uses this model per sensor, replacing
// the old random_ber_val() blind uniform draw.
// channel_quality_loop() thread is retained — it calls
// update_channel_quality() every slotframe as before.
// ============================================================

constexpr double BER_MAX     = 0.6;
constexpr int    LQI_MAX     = 255;
constexpr int    LQI_MIN     = 0;
constexpr int    LQI_THRESH  = 100;
constexpr int    LQI_TYPE[4] = { 210, 145, 175, 100 };

// Path loss parameters
// n = 3.5: dense industrial environment (machinery, metal shelving, walls)
// noise floor = -75 dBm: models real industrial interference
//   (WiFi, motors, switching power supplies, other 802.15.4 networks)
//   This is 25 dB above the nRF52840 sensitivity floor (-100 dBm),
//   which is realistic for a busy factory floor.
// Result: sensors at 25 m and 30 m fall below LQI threshold → LQI drops.
constexpr double PL_TX_DBM     = static_cast<double>(NRF_TX_POWER_DBM); // 0 dBm
constexpr double PL_REF_DB     = 40.0;  // PL(1 m) reference loss (dB)
constexpr double PL_EXPONENT   = 3.5;   // Path loss exponent (dense industrial)
constexpr double PL_REF_DIST_M = 1.0;   // Reference distance d0 (m)
constexpr double PL_NOISE_DBM  = -75.0; // Noise floor (industrial interference) (dBm)
constexpr double PL_FADING_STD = 2.0;   // Short-term fading σ (dB) — increased for realism

// Sensor distances from the coordinator (metres).
//
// Generated automatically using linear spacing from DIST_MIN_M to DIST_MAX_M.
// Sensor 0 is closest, sensor (number_of_sensors−1) is farthest.
//
// To change the deployment range, edit only DIST_MIN_M and DIST_MAX_M.
// To override individual sensor distances, replace the auto-generated
// array with a manual initialiser list of exactly number_of_sensors values.
//
// Formula:  d(i) = DIST_MIN_M + i × (DIST_MAX_M − DIST_MIN_M) / (N − 1)
constexpr double DIST_MIN_M = 3.0;   // nearest sensor distance (m)
constexpr double DIST_MAX_M = 80.0;  // farthest sensor distance (m)

// Build the distance array at compile time (C++17 constexpr)
constexpr auto make_sensor_distances()
    {
    std::array<double, number_of_sensors> d{};
    for(int i = 0; i < number_of_sensors; i++)
        {
        // Linear interpolation between DIST_MIN_M and DIST_MAX_M.
        // When number_of_sensors == 1, all sensors are at DIST_MIN_M.
        const double t = (number_of_sensors > 1)
                       ? static_cast<double>(i) / (number_of_sensors - 1)
                       : 0.0;
        d[i] = DIST_MIN_M + t * (DIST_MAX_M - DIST_MIN_M);
        }
    return d;
    }

constexpr auto SENSOR_DIST_M = make_sensor_distances();

// Log-distance path loss at distance d (dB)
inline double path_loss_db(double d_m)
    { if(d_m < PL_REF_DIST_M) d_m = PL_REF_DIST_M;
      return PL_REF_DB + 10.0 * PL_EXPONENT * log10(d_m / PL_REF_DIST_M); }

// Received power at distance d (dBm), before fading
inline double rx_power_dbm(double d_m)
    { return PL_TX_DBM - path_loss_db(d_m); }

// BER from received power (dBm) via erfc SNR approximation
inline double rx_power_to_ber(double p_rx_dbm)
    { const double snr = pow(10.0, (p_rx_dbm - PL_NOISE_DBM) / 10.0);
      if(snr <= 0.0) return BER_MAX;
      return min(BER_MAX, max(0.0, 0.5 * erfc(sqrt(snr)))); }

// Compute BER for sensor_id, applying per-update Gaussian fading.
// Called by update_channel_quality() each slotframe.
inline double sensor_distance_ber(int sensor_id)
    {
    static thread_local std::mt19937_64 rng(
        static_cast<unsigned>(std::chrono::steady_clock::now()
                              .time_since_epoch().count()));
    std::normal_distribution<double> fading(0.0, PL_FADING_STD);
    const double p_rx = rx_power_dbm(SENSOR_DIST_M[sensor_id]) + fading(rng);
    return rx_power_to_ber(p_rx);
    }

// Conversion helpers
inline int  dbm_to_rssi_raw(int dbm)
    { return max(-128, min(127,(dbm-NRF_RSSI_OFFSET)/NRF_RSSI_SCALE)); }
inline int  ber_to_rssi_dbm(double ber)
    { return (ber<=0.0)?0:static_cast<int>(-100.0*(ber/BER_MAX)); }
inline int  ber_to_corr(double ber)
    { if(ber<=0.0) return 110; if(ber>=BER_MAX) return 50;
      return static_cast<int>(110.0-60.0*(ber/BER_MAX)); }
inline int  corr_to_lqi(int corr)
    { constexpr int a=50; constexpr float b=255.0f/60.0f;
      return max(LQI_MIN,min(LQI_MAX,static_cast<int>((corr-a)*b))); }
inline int  ber_to_lqi(double ber)             { return corr_to_lqi(ber_to_corr(ber)); }
inline bool lqi_acceptable(int lqi, int dt)    { return lqi>=((dt>=0&&dt<4)?LQI_TYPE[dt]:LQI_THRESH); }
inline bool nrf_cca_channel_clear(int lqi_val) { return lqi_val<LQI_THRESH; }

const int HOPPING_SEQ[HOPPING_SEQ_LEN] = { 4,15,2,11,8,1,14,7,12,5,0,9,6,13,3,10 };

inline int get_tsch_channel(uint64_t asn, int ch_offset)
    { long long raw = static_cast<long long>(asn%HOPPING_SEQ_LEN)+ch_offset;
      int idx = static_cast<int>(((raw%HOPPING_SEQ_LEN)+HOPPING_SEQ_LEN)%HOPPING_SEQ_LEN);
      return HOPPING_SEQ[idx]%NO_OF_CHANNELS; }

inline int channel_index_to_physical(int idx) { return idx+11; }

// nRF52840 FREQUENCY register = 2×(channel_MHz − 2400)
// CH11=2405 MHz → 10,  CH26=2480 MHz → 160
inline int nrf_freq_reg(int phy_ch)
    { return 2*(2405+5*(phy_ch-11)-2400); }

constexpr uint8_t LINK_OPT_TX           = 0x01;
constexpr uint8_t LINK_OPT_RX           = 0x02;
constexpr uint8_t LINK_OPT_SHARED       = 0x04;
constexpr uint8_t LINK_OPT_TIMEKEEPING  = 0x08;
constexpr uint8_t LINK_TYPE_NORMAL      = 0x00;
constexpr uint8_t LINK_TYPE_ADVERTISING = 0x01;

// ============================================================
// SECTIONS 12–14: TSCH PROTOCOL STRUCTURES
// ============================================================

struct TschSyncIE     { uint64_t asn=0; uint8_t join_metric=0; };
struct TschTimeslotIE { uint8_t ts_template_id=MAC_TSCH_TEMPLATE_ID; };
struct TschChHopIE    { uint8_t hopping_seq_id=0; uint16_t channel_offset=0; };

struct TschLinkIEEntry
    { uint16_t timeslot=0,channel_offset=0; uint8_t link_options=0; };

struct TschSlotframeLinkIE
    { uint8_t slotframe_handle=SLOTFRAME_HANDLE; uint16_t slotframe_size=SLOTFRAME_SIZE;
      uint8_t num_links=0; vector<TschLinkIEEntry> links; };

struct TschEB
    { bool pan_coord=true; uint8_t join_metric=0; uint8_t seq_num=0;
      TschSyncIE sync_ie; TschTimeslotIE ts_ie; TschChHopIE ch_hop_ie;
      TschSlotframeLinkIE sf_link_ie;
      double tx_time_us=0.0; uint64_t asn_at_tx=0;
      int phy_channel=0; int freq_reg=0; };

struct TschLink
    { uint16_t link_handle,slotframe_handle,timeslot,channel_offset;
      uint8_t  link_options,link_type;
      uint16_t node_addr;
      int      sensor_id,phy_channel,freq_reg; };

struct TschSyncState
    { bool synced=false; uint8_t join_metric=0xFF;
      uint64_t local_asn=0; double last_sync_us=0.0; int lost_eb_count=0; };

struct TschNeighborEntry
    { uint16_t short_addr=0xFFFF; bool is_time_source=false;
      int link_quality=0; int8_t rssi_dbm=-128;
      uint64_t last_seen_asn=0; int num_rx=0; uint8_t join_metric=0xFF; };

struct CsmaCaState
    { int NB=0,CW=2,BE=MAC_MIN_BE,min_be=MAC_MIN_BE;
      void reset(){NB=0;CW=2;BE=min_be;}
      double backoff_us(int r) const
          {return static_cast<double>(r%(1<<BE))*aUnitBackoffPeriod_us;} };

struct node_parameters
    { int data_size=0,data_generation_rate=0,frequency_rate=0,
          deadline=0,data_type=3,no_trans=0,seq_num=0;
      double starting_slot=0.0;
      SensorPayload payload; };

// ============================================================
// SECTION 15: GLOBAL SIMULATION STATE
// ============================================================

std::chrono::steady_clock::time_point wall_start;

SensorNode sensor_nodes[1+number_of_sensors];

TschLink tsch_link_table[SLOTFRAME_SIZE];
int      num_links = 0;

uint64_t global_asn=0;
mutex    asn_mutex;
uint32_t global_slot_count=0;

TschSyncState             tsch_sync[number_of_sensors];
vector<TschNeighborEntry> neighbor_table[number_of_sensors];

TschEB last_eb;
mutex  eb_mutex;

CsmaCaState csma_eb;
CsmaCaState csma_sensor[number_of_sensors];

double sensor_ber[number_of_sensors]={};
int    sensor_lqi[number_of_sensors]={};
mutex  ber_mutex;

vector<vector<node_parameters>> nodes(number_of_sensors);
vector<vector<node_parameters>> nodes_emg(number_of_sensors);
vector<vector<double>> delay_time(number_of_sensors);
vector<vector<double>> emg_delay_time(number_of_sensors);
mutex nodes_mtx[number_of_sensors];
int   max_buffer_size[number_of_sensors];

vector<int>    packet_count(number_of_sensors,0);
vector<int>    emg_packet_count(number_of_sensors,0);
vector<int>    packet_drop_buffer(number_of_sensors,0);
int packet_drop=0,packet_drop_emg=0,cap_packet=0,cfp_packet=0;

vector<double> latency_n(number_of_sensors,0.0);
vector<double> latency_e(number_of_sensors,0.0);
int count_p=0,emg_count_p=0;

int    blacklist[NO_OF_CHANNELS]={};
int    slot_used=0,slot_total=0;
double cui_lqi_sum=0.0;
int    cui_count=0,slotframe_count=0;

int    radio_rampup_count=0;
double radio_rampup_energy_J=0.0;
int    tx_overflow_count=0,rx_overflow_count=0,cca_miss_count=0;
double dma_overhead_us=0.0;

int    sensor_acq_total=0;
double sensor_acq_energy_J=0.0;

double ber_time=0.0;
int    first_done=0,check_set=0;
const  int x=number_of_sensors/4;

// ============================================================
// SECTION 16: SIMULATION TIMING UTILITIES
// ============================================================

inline double now_us()
    { using namespace std::chrono;
      return static_cast<double>(
          duration_cast<microseconds>(steady_clock::now()-wall_start).count()); }

inline void   wait_until_us(double t){while(now_us()<t){}}
inline bool   sim_done(){return now_us()>=SIM_TIME_S*1.0e6;}
inline double running_mean(double om,double nv,int c){return(om*(c-1)+nv)/c;}
inline double nrf_frame_tx_us(int p)
    {return NRF_RAMPUP_US+bytes_to_us(PHY_SHR_BYTES+PHY_PHR_BYTES+p);}

inline void nrf_radio_accumulate_energy(NRF_RadioDevice& dev, double dur_us)
    {
    double r=NRF_E_RADIO_OFF;
    switch(dev.state)
        { case NRF_RadioState::DISABLED:    r=NRF_E_SYSTEM_ON; break;
          case NRF_RadioState::STANDBY:     r=NRF_E_RADIO_OFF; break;
          case NRF_RadioState::RXRU:        r=NRF_E_RADIO_RX;  break;
          case NRF_RadioState::RXIDLE:      r=NRF_E_RADIO_RX;  break;
          case NRF_RadioState::RX:          r=NRF_E_RADIO_RX;  break;
          case NRF_RadioState::TXRU:        r=NRF_E_RADIO_TX;  break;
          case NRF_RadioState::TX_PREAMBLE: r=NRF_E_RADIO_TX;  break;
          case NRF_RadioState::TX_FRAME:    r=NRF_E_RADIO_TX;  break;
          case NRF_RadioState::TX_ACK:      r=NRF_E_RADIO_TX;  break; }
    dev.energy_J+=r*dur_us;
    }

inline void radio_transition(NRF_RadioDevice& dev, NRF_RadioState ns, double dur_us)
    {if(dur_us>0.0)nrf_radio_accumulate_energy(dev,dur_us);dev.state=ns;}

// ============================================================
// SECTION 17: RANDOM NUMBER UTILITIES
// ============================================================

inline int current_time_ns()
    {struct timespec ts;clock_gettime(CLOCK_REALTIME,&ts);
     return static_cast<int>(ts.tv_nsec);}

inline int rand_int(int lo,int hi)
    {static thread_local std::mt19937 rng(static_cast<unsigned>(current_time_ns()));
     return std::uniform_int_distribution<int>(lo,hi)(rng);}

inline double rand_double(double lo,double hi)
    {static thread_local std::mt19937_64 rng(static_cast<unsigned>(current_time_ns()));
     return std::uniform_real_distribution<double>(lo,hi)(rng);}

inline int random_be(int n){return rand_int(0,max(0,n));}

// random_ber_val() is retained for reference / fallback only.
// Production code uses sensor_distance_ber(sensor_id) instead.
inline double random_ber_val(){return rand_double(0.0,BER_MAX);}

#endif // NRF52840_TSCH_STAR_H
