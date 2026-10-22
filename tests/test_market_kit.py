import pytest

from local_assets_engine.presets import PresetError
from local_assets_engine.recipes.market_kit import prepare, PIECES


def test_market_parts_reject_unknown_or_empty():
    for pieces in ([], ['../outside'], 'stall'):
        with pytest.raises(PresetError):
            prepare({'pieces': pieces}, {}, None)


def test_articulated_market_inventory_and_order():
    params, _ = prepare({'pieces': ['player', 'stall', 'player']}, {}, None)
    assert params['pieces'] == ['player', 'stall']
    assert {'lantern_cursed', 'lantern_vault', 'delivery_cart', 'cat'} <= set(PIECES)
    assert prepare({}, {}, None)[0]['pieces'] == list(PIECES)
