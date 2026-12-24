"""Art-directed, articulated market assets with explicit Unity material roles."""
from __future__ import annotations

import json
import sys
from typing import Any

from ..presets import PresetError
from .base import Recipe, int_param

PIECES = ('lantern_paper', 'lantern_bell', 'lantern_royal', 'lantern_cursed', 'lantern_vault',
          'moon_coffer', 'coin_pouch', 'delivery_cart', 'stall', 'steamer', 'teapot', 'teacup',
          'silk_roll', 'basket', 'crate', 'wind_chime', 'key', 'fish', 'smoke_pot',
          'player', 'cat', 'merchant', 'street_lamp', 'sign_frame', 'stone_tile', 'planter',
          'moon_hat', 'petal_cape', 'screen', 'facade', 'entry_arch', 'warehouse_door')


def prepare(params: dict[str, Any], presets, store):
    pieces = params.get('pieces', list(PIECES))
    if not isinstance(pieces, list) or not pieces or any(p not in PIECES for p in pieces):
        raise PresetError('pieces는 시장 키트 부품 목록에서 고릅니다.')
    return {'pieces': list(dict.fromkeys(pieces)),
            'seed': int_param(params, 'seed', 221022, 0, 2**31-1)}, '달빛 야시장 · 수공예 에셋 키트'


def run(ctx):
    folder = ctx.dir / 'market'
    with ctx.stage('market-build', '야시장 모델·재질·아이콘·검수판 만들기') as stage:
        stage.run([sys.executable, '-m', 'local_assets_engine.tools.market_build',
                   '--output', folder, '--pieces', ','.join(ctx.params['pieces']),
                   '--seed', str(ctx.params['seed'])])
    report = json.loads((folder/'market.json').read_text())
    for name in ctx.params['pieces']:
        item = report['pieces'][name]
        asset = ctx.add_asset(kind='mesh', role='final', file=folder/item['glb'],
                             preview=folder/item['preview'], meta={
                                 'variant': 'market-kit', 'name': name, 'stats': item,
                                 'manifest': ctx.rel(folder/'market.json'),
                                 'fbx': ctx.rel(folder/item['fbx']),
                                 'icon': ctx.rel(folder/item['icon']),
                                 'reviewFile': ctx.rel(folder/'review.png'),
                                 'processingVersion': 2})
        if item['triangles'] > 24000:
            ctx.add_finding(severity='warn', code='mesh.market_triangles', asset_id=asset['id'],
                            where=name, params={'triangles': item['triangles']},
                            evidence=[folder/'market.json'])
        if item['exportProblems']:
            ctx.add_finding(severity='fail', code='mesh.game_export_mismatch', asset_id=asset['id'],
                            where=name, params={'problems':item['exportProblems']},
                            evidence=[folder/'market.json'])


MARKET_KIT = Recipe('market-kit', '달빛 야시장 키트', prepare, run)
