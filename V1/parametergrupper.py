from Parametrar_enum import Alla_parametrar, MarketData, Identifiers, Delisting, Fundamentals, Factors, Macro, TimeMeta

Test1 = [
    Identifiers.EXCHCD.value,
    Identifiers.SICCD.value,
    MarketData.VOL.value,
    MarketData.RET.value,
    MarketData.BID.value,
    MarketData.ASK.value,
    MarketData.CFACPR.value,
]

class Variabelgrupper(Enum):
    Test1 = "Test1"

TEST_MAP = {
    Variabelgrupper.Test1: [
        Identifiers.EXCHCD.value,
        Identifiers.SICCD.value,
        MarketData.VOL.value,
        MarketData.RET.value,
        MarketData.BID.value,
        MarketData.ASK.value,
        MarketData.CFACPR.value,
    ]
}