from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_DIR = Path("data/raw")
GRID_FILE = Path("data/grid/grd1_train.mat")
PROCESSED_DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("outputs")
CHECKPOINT_DIR = Path("checkpoints")

SEED = 345
# Set the output directory name manually for this experiment.
RUN_NAME = f"2026-12-17_{SEED}"
INPUT_HOURS = 24
TRAIN_FRACTION = 0.8  # Fraction of events assigned to training.
BATCH_SIZE = 16
EPOCHS = 100

USE_PHYSICS = False
PHYSICS_EPOCHS = 400
LEARNING_RATE = 1e-3
DROPOUT_RATE = 0.2
NUM_WORKERS = 0
VALIDATION_INTERVAL = 1

# Channel order in the source HDF5 files.
CHANNEL_NAMES = ("surge_sim","currentu","currentv","pressure","windu","windv","tide",)
INPUT_CHANNELS = (3, 4, 5, 6)
OUTPUT_CHANNELS = (0, 1, 2)
STRESS_NAMES = ("radsu", "radsv")

# Event order used by time_inum.h5 in the original data export.
ALL_EVENT_IDS = (
    "0010", "0103", "0104", "0107", "0108", "0110", "0114", "0116", "0123",
    "0204", "0212", "0214", "0220", "0307", "0312", "0313", "0404", "0409", "0510",
    "0518", "0519", "0521", "0601", "0605", "0606", "0707", "0714", "0722",
    "0801", "0806", "0808", "0809", "0812", "0814", "0817", "0903", "0906",
    "0907", "0915", "1003", "1006", "1103", "1104", "1205", "1206", "1208",
    "1213", "1214", "1223", "1224", "1305", "1306", "1309", "1310", "1319", "1321",
    "1329", "1330", "1409", "1410", "1415", "1510", "1513", "1522", "1601",
    "1603", "1604", "1608", "1614", "1617", "1619", "1622", "1702", "1704",
    "1707", "1709", "1713", "1714", "1716", "1720", "1804", "1809", "1816", "1822",
    "1823", "1904", "1907", "1911", "1914", "1924", "1928", "2002", "2003",
    "2006", "2007", "2011", "2016", "2020", "2107", "2109", "2117", "2118",
    "2122", "2203", "2207", "2209", "2222", "2304", "2309", "2311", "2314",
    "2402", "2404", "2411", "2506", "2511", "2516", "2517", "2518", "2521",
)
TRAIN_VALIDATION_IDS = (
    "0103", "0104", "0107", "0114", "0116", "0204", "0212", "0214",
    "0307", "0312", "0313", "0409", "0510", "0518", "0601", "0606",
    "0707", "0714", "0801", "0806", "0809", "0812", "0814", "0817",
    "0903", "0906", "0907", "0915", "1003", "1006", "1103", "1104",
    "1205", "1206", "1208", "1213", "1214", "1305", "1306", "1309",
    "1319", "1329", "1409", "1415", "1510", "1522", "1604", "1608",
    "1619", "1622", "1702", "1707", "1713", "1714", "1716", "1720",
    "1804", "1809", "1816", "1822", "1823", "1907", "1911", "1914",
    "2002", "2006", "2007", "2016", "2107", "2109", "2117", "2118",
    "2122", "2203", "2207", "2209", "2222",
)
TEST_IDS = (
    "2304", "2309", "2311", "2314", "2402", "2404", "2411",
    "2506", "2511", "2516", "2517", "2518", "2521",
)

# Numerical settings not specified in the manuscript are documented in the README.
DEPTH_ROUGHNESS_MANNING = 0.018
AIR_DENSITY = 1.26
WATER_DENSITY = 1025.0
GRAVITY = 9.81
EARTH_RADIUS_M = 6_371_000.0
ROTATION_RATE = 7.2921159e-5
RKGM_NEIGHBORS = 25
RKGM_POLYNOMIAL_ORDER = 2
TIME_STEP_SECONDS = 3600.0

