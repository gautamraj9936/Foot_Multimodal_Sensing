import time
from adi_study_watch import SDK

sdk = SDK("COM9", mac_address="C4-02-E1-62-34-B0")
temp = sdk.get_temperature_application()

def cb(d):
    print(d)          # dump WHOLE packet -> see real keys

temp.set_callback(cb)
temp.start_sensor()
temp.enable_csv_logging("adi_temp.csv")
temp.subscribe_stream()
time.sleep(20)
temp.unsubscribe_stream()
temp.disable_csv_logging()
temp.stop_sensor()