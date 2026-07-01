# adpd_freq_hz = 100, eda_freq_hz = 3, temp_freq_hz = 1

import time
from adi_study_watch import SDK


if __name__ == "__main__":
    sdk = SDK("COM9", mac_address="C4-02-E1-62-34-B0")
    adpd_app = sdk.get_adpd_application()
    eda_app  = sdk.get_eda_application()
    temp_app = sdk.get_temperature_application()

    adpd_streams = [adpd_app.STREAM_ADPD6, adpd_app.STREAM_ADPD7,
                    adpd_app.STREAM_ADPD8, adpd_app.STREAM_ADPD9]
    adpd_files   = ["adi_green.csv", "adi_red.csv", "adi_IR.csv", "adi_blue.csv"]

    # ── configure ──
    adpd_app.load_configuration(adpd_app.DEVICE_G_R_IR_B)
    adpd_app.enable_agc([adpd_app.LED_GREEN, adpd_app.LED_RED,
                         adpd_app.LED_IR, adpd_app.LED_BLUE])
    adpd_app.set_sampling_frequency(150)

    # ── start ──
    adpd_app.start_sensor()
    temp_app.start_sensor()
    eda_app.start_sensor()

    # ── enable logging ──
    for stream, fname in zip(adpd_streams, adpd_files):
        adpd_app.enable_csv_logging(fname, stream=stream)
    temp_app.enable_csv_logging("adi_temp.csv")
    eda_app.enable_csv_logging("adi_eda.csv")

    # ── subscribe ──
    for stream in adpd_streams:
        adpd_app.subscribe_stream(stream)
    temp_app.subscribe_stream()
    eda_app.subscribe_stream()

    # ── collect ──
    print("Collecting data for 120 seconds...")
    time.sleep(120)
    print("Data collection complete.")

    # ── teardown: STOP first, drain, THEN unsubscribe, THEN disable logging ──
    adpd_app.stop_sensor()
    temp_app.stop_sensor()
    eda_app.stop_sensor()

    time.sleep(1)   # let last ADPD ch1/ch2 pairs complete -> kills the warning + truncation

    for stream in adpd_streams:
        adpd_app.unsubscribe_stream(stream)
    temp_app.unsubscribe_stream()
    eda_app.unsubscribe_stream()

    for stream in adpd_streams:
        adpd_app.disable_csv_logging(stream=stream)
    temp_app.disable_csv_logging()
    eda_app.disable_csv_logging()