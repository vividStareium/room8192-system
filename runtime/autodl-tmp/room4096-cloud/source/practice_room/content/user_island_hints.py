"""Training hint references for the manual-room card catalog."""

# Existing bundle IDs retain their original legacy names. New IDs use the
# verified BWIKI row number and the shop's canonical name for that row.
_HINTS = {
    '良バ場○': ('bwiki-200152', '良好场地○'),
    '直線巧者': ('bwiki-200362', '直線巧者'),
    '末脚': ('bwiki-200512', '尾段加速'),
    'スタミナキープ': ('stamina-keep', 'スタミナキープ'),
    'がんばり屋': ('bwiki-201402', '努力不懈'),
    'ウマ好み': ('bwiki-201591', '喜爱赛马娘'),
    'スリップストリーム': ('bwiki-201651', '尾流'),
    'しとやかな足取り': ('bwiki-202532', '优雅的步伐'),
    'イグニッション': ('bwiki-202602', '点火'),
    '折れない心': ('bwiki-202722', '坚毅之心'),
    '夢への挑戦': ('bwiki-203632', '挑战梦想'),
    '心惹かれて': ('bwiki-203852', '为之倾心'),
    '気ままな足取り': ('bwiki-203862', '随兴的步伐'),
    '臨機応変': ('bwiki-200502', '临机应变'),
    '好位追走': ('good-position', '好位追走'),
    '先行コーナー○': ('bwiki-201322', '先行コーナー◯'),
    '直滑降': ('bwiki-201342', '直线滑下'),
    '確かな足取り': ('bwiki-202432', '稳健的步伐'),
    '飛躍の予感': ('premonition-of-a-leap', '飞跃的预感（飛躍の予感）'),
    '垂れウマ回避': ('avoid-obstruction', '垂れウマ回避'),
    '尻尾上がり': ('bwiki-201611', '尻尾上がり'),
    '型破り': ('bwiki-202522', '破格'),
    '快速': ('bwiki-202552', '快速'),
    '一歩ずつ前へ': ('bwiki-203362', '一步一步向前'),
    '比類なき': ('bwiki-203502', '无与伦比'),
    '健脚': ('bwiki-203662', '强健脚力'),
    '根幹距離○': ('bwiki-200132', '主要距离○'),
    'ペースアップ': ('bwiki-200462', '加速步调'),
    'ありったけ': ('bwiki-201702', '倾注一切'),
    '闘争心': ('bwiki-202092', '斗争心'),
    '食らいつき': ('bwiki-202472', '咬住不放'),
    '晴れの日○': ('bwiki-200212', '晴天○'),
    '抜け出し準備': ('breakaway-preparation', '抜け出し準備'),
    'テンポアップ': ('bwiki-200722', '加快节奏'),
    '中距離直線○': ('middle-straight', '中距離直線◯'),
    'ホークアイ': ('bwiki-201122', '鹰眼'),
    '先行直線○': ('pace-straight', '先行直線◯'),
    '右回り○': ('right-turn', '右回り◯'),
    '秋ウマ娘○': ('autumn-runner', '秋ウマ娘◯'),
    '外枠得意○': ('outer-post', '外枠得意◯'),
    '直線加速': ('straight-acceleration', '直線加速'),
    '京都レース場○': ('bwiki-200062', '京都赛场○'),
    '道悪○': ('bad-track', '道悪◯'),
    '雨の日○': ('bwiki-200232', '下雨天○'),
    'コーナー巧者○': ('corner-adept', 'コーナー巧者◯'),
    '深呼吸': ('bwiki-200742', '深呼吸'),
    '内弁慶': ('benkei', '内弁慶'),
    '別腹タンク': ('extra-tank', '別腹タンク'),
    'コーナー回復○': ('corner-recovery', 'コーナー回復◯'),
    '差し切り体勢': ('bwiki-200602', '居中超前姿势'),
    '長距離直線○': ('long-straight', '長距離直線◯'),
    'パス上手': ('bwiki-201202', '熟练超越'),
    '差しコーナー○': ('bwiki-201392', '居中弯道○'),
    '十万バリキ': ('bwiki-201412', '十万冲劲'),
    '恐れぬ心': ('bwiki-202122', '无畏之心'),
    'がむしゃら': ('bwiki-202422', '不顾一切'),
    '集中力': ('concentration', '集中力'),
    'ポジションセンス': ('bwiki-200452', '取位天赋'),
    '先駆け': ('bwiki-200532', '先锋'),
    '先頭プライド': ('bwiki-201272', '领先的自尊'),
    '逃げ直線○': ('front-straight', '逃げ直線◯'),
    '逃げコーナー○': ('bwiki-201252', '领头弯道○'),
    '直線一気': ('bwiki-200642', '直线一口气'),
    '上昇気流': ('bwiki-200702', '上升气流'),
    'ワンチャンス': ('bwiki-202082', '机不可失'),
    '前のめり': ('bwiki-202102', '积极前进'),
    'マイルコーナー○': ('bwiki-201042', '一哩弯道○'),
    '負けん気': ('bwiki-201072', '不服输'),
    '布石': ('bwiki-201092', '布局'),
    '一足飛び': ('bwiki-202402', '一飞冲天'),
    '向こう見ず': ('bwiki-202502', '不顾后果'),
    '心弾んで': ('bwiki-202672', '雀跃'),
    '積極策': ('bwiki-200682', '积极应对'),
    '攻めの姿勢': ('bwiki-202372', '进攻的姿态'),
    '外差し準備': ('outside-preparation', '外差し準備'),
    'スプリントギア': ('bwiki-200652', '短途档位'),
    '短距離直線○': ('bwiki-200962', '短距离直线○'),
    '仕掛け準備': ('bwiki-201002', '准备进攻'),
    'プレッシャー': ('bwiki-202542', '压力'),
    'ひたむき前進': ('bwiki-202752', '专注前进'),
    '左回り○': ('bwiki-200022', '逆时针○'),
    '地固め': ('bwiki-201601', '打好基础'),
    '交流重賞○': ('bwiki-202252', '交流主要竞赛○'),
    '明るい兆し': ('bwiki-202262', '明朗之兆'),
    '砂浴び○': ('bwiki-202302', '沙浴○'),
    '踏み込み上手': ('bwiki-202332', '熟练迈步'),
    '自信家': ('bwiki-202652', '自信家'),
    'ダート直線○': ('bwiki-203093', '沙地直线○'),
    'ダートコーナー○': ('bwiki-203103', '沙地弯道○'),
    '位置取り押し上げ': ('position-push', '位置取り押し上げ'),
    '登山家': ('bwiki-201581', '登山家'),
    '端緒': ('bwiki-203242', '开端'),
    '駆け降り': ('bwiki-203322', '急降'),
    '長距離コーナー○': ('long-corner', '長距離コーナー◯'),
    '栄養補給': ('nutrition', '栄養補給'),
    '先行のコツ○': ('bwiki-201532', '前列的诀窍○'),
    '勝利に向かって': ('bwiki-202762', '迈向胜利'),
    '冷静': ('bwiki-201492', '冷静'),
    '早仕掛け': ('bwiki-202022', '提前进攻'),
    '打開策': ('bwiki-202382', '突围计策'),
    '込み上げる熱': ('bwiki-202662', '涌现热量'),
    '推力十分': ('bwiki-202902', '推力十足'),
    '好機を捉えて': ('bwiki-202972', '紧抓良机'),
    '影を追って': ('bwiki-203752', '逐影'),
    'アクセラレーション': ('bwiki-201062', '加速度'),
    '差しのコツ○': ('bwiki-201542', '差しのコツ◯'),
    '下り坂巧者': ('bwiki-202172', '下坡灵巧'),
    '一歩から': ('bwiki-202642', '始于足下'),
    '阪神レース場○': ('bwiki-200052', '阪神赛场○'),
    '曇りの日○': ('bwiki-200222', '阴天○'),
    '真っ向勝負': ('bwiki-201902', '正面对决'),
    '抜かりなし': ('bwiki-202192', '毫无破绽'),
    '中距離コーナー○': ('middle-corner', '中距離コーナー◯'),
    '遊びはおしまいっ！': ('bwiki-201661', '游戏到此为止了！'),
    '渾身の足取り': ('bwiki-202872', '全力以赴的步伐'),
}


def add_user_hints(skills: list[dict], cards: list[dict]) -> None:
    """Resolve the supplied user cards in source order, then update both lists in memory."""
    existing = {row['id']: row['legacy_name'] for row in skills}
    additions = {}
    pools = []
    for card in cards:
        if 'hint_skill_names_ja' not in card:
            continue
        refs = []
        for name in card['hint_skill_names_ja']:
            if name not in _HINTS:
                raise ValueError(f"{card['card_id']}: unknown training hint {name!r}")
            ref, legacy_name = _HINTS[name]
            if ref in existing:
                if existing[ref] != legacy_name:
                    raise ValueError(f'{ref}: conflicting legacy skill name')
            elif ref.startswith('bwiki-'):
                additions.setdefault(
                    ref, dict(id=ref, legacy_name=legacy_name, source_ids=list(card['source_ids']))
                )
            else:
                raise ValueError(f'{ref}: missing skill in base content')
            refs.append(ref)
        pools.append((card, refs))

    skills.extend(additions.values())
    for card, refs in pools:
        card['hint_skill_ids'] = refs
