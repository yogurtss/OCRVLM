#!/usr/bin/env python3
"""Build leak-free real OmniDocBench table splits and 2x2 controlled structural counterfactuals.

Outputs under ``data/benchmarks/table_struct/``:
- ``real_table_dev.jsonl``  (up to 50 real OmniDocBench tables)
- ``real_table_lock.jsonl`` (up to 29 plain tables)
- ``cf_table_dev.jsonl``    (2x2 controlled structural counterfactuals: colspan, rowspan, cross-row lexical)
- ``cf_table_lock.jsonl``   (disjoint layout/topic families for held-out validation)

Enforces 0 document-group overlap with ``mini_paddle_dev.jsonl``, ``mini_paddle_lock.jsonl``,
``full_paddle_eval.jsonl``, and 0 overlap between dev and lock. These tables can overlap the HNSD training pool.
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
from pathlib import Path
import random
import sys

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_ROOT = (REPO_ROOT / os.getenv("OCR_BENCH_ROOT", "data/benchmarks")).resolve()
RAW_OMNI = BENCH_ROOT / "raw" / "OmniDocBench"
OUT_ROOT = BENCH_ROOT / "table_struct"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from build_mini_suite import omni_doc_group, poly_to_bbox, safe_crop_filename  # noqa: E402


def resolve_cjk_font() -> Path:
    candidates = [
        Path("/mnt/c/Windows/Fonts/msyh.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
    ]
    if os.getenv("OCR_FONT"):
        candidates.insert(0, Path(os.environ["OCR_FONT"]))
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError("No CJK font found for rendering table counterfactuals.")


def load_used_groups() -> set[str]:
    used: set[str] = set()
    manifests = [
        BENCH_ROOT / "mini_suite" / "mini_paddle_dev.jsonl",
        BENCH_ROOT / "mini_suite" / "mini_paddle_lock.jsonl",
        BENCH_ROOT / "full_suite" / "full_paddle_eval.jsonl",
    ]
    for mp in manifests:
        if not mp.exists():
            raise FileNotFoundError(f"Build mini and full manifests first: {mp}")
        for line in mp.open(encoding="utf8"):
            if line.strip():
                r = json.loads(line)
                if r.get("group_id"):
                    used.add(r["group_id"])
    return used


def build_real_table_splits(rng: random.Random, dev_span: int = 23, dev_plain: int = 27, lock_span: int = 0, lock_plain: int = 29):
    used_groups = load_used_groups()
    omni = json.loads((RAW_OMNI / "OmniDocBench.json").read_text(encoding="utf8"))

    by_group_span: dict[str, list[dict]] = collections.defaultdict(list)
    by_group_plain: dict[str, list[dict]] = collections.defaultdict(list)

    for entry in omni:
        img_name = Path(entry["page_info"]["image_path"]).name
        img_abs = RAW_OMNI / "images" / img_name
        if not img_abs.exists():
            continue
        grp = omni_doc_group(img_name)
        if grp in used_groups:
            continue
        attr = entry["page_info"].get("page_attribute", {})
        lang = "zh" if attr.get("language") == "simplified_chinese" else ("en" if attr.get("language") == "english" else "mixed")
        data_source = attr.get("data_source", "unknown")

        dets = [b for b in entry.get("layout_dets", []) if not b.get("ignore", False)]
        tbl_idx = 0
        for b in dets:
            if b.get("category_type") != "table" or not b.get("html"):
                continue
            html = b["html"].strip()
            if "<table" not in html.lower() or "<tr" not in html.lower():
                continue
            has_span = ("colspan" in html.lower()) or ("rowspan" in html.lower())
            item = {
                "group_id": grp,
                "img_abs": img_abs,
                "img_name": img_name,
                "poly": b.get("poly"),
                "html": html,
                "has_span": has_span,
                "lang": lang,
                "data_source": data_source,
                "tbl_idx": tbl_idx,
            }
            tbl_idx += 1
            if has_span:
                by_group_span[grp].append(item)
            else:
                by_group_plain[grp].append(item)

    # Disjoint document groups between span-selected and plain-selected, and between dev and lock
    span_groups = sorted(by_group_span.keys())
    rng.shuffle(span_groups)
    dev_span_items: list[dict] = []
    lock_span_items: list[dict] = []
    taken_groups: set[str] = set()

    for g in span_groups:
        items = by_group_span[g]
        rng.shuffle(items)
        pick = items[0]
        if len(dev_span_items) < dev_span:
            dev_span_items.append(pick)
            taken_groups.add(g)
        elif len(lock_span_items) < lock_span:
            lock_span_items.append(pick)
            taken_groups.add(g)
        if len(dev_span_items) >= dev_span and len(lock_span_items) >= lock_span:
            break

    plain_groups = sorted(g for g in by_group_plain.keys() if g not in taken_groups)
    rng.shuffle(plain_groups)
    dev_plain_items: list[dict] = []
    lock_plain_items: list[dict] = []
    for g in plain_groups:
        items = by_group_plain[g]
        rng.shuffle(items)
        pick = items[0]
        if len(dev_plain_items) < dev_plain:
            dev_plain_items.append(pick)
            taken_groups.add(g)
        elif len(lock_plain_items) < lock_plain:
            lock_plain_items.append(pick)
            taken_groups.add(g)
        if len(dev_plain_items) >= dev_plain and len(lock_plain_items) >= lock_plain:
            break

    crop_dir = OUT_ROOT / "real_crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    def materialize(items: list[dict], split: str) -> list[dict]:
        rows: list[dict] = []
        for it in items:
            with Image.open(it["img_abs"]) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                bbox = poly_to_bbox(it["poly"], w, h, pad=8)
                if bbox is None:
                    continue
                crop = rgb.crop(bbox)
            stem = Path(it["img_name"]).stem
            fname = safe_crop_filename(f"rtbl_{split}", stem, f"t{it['tbl_idx']}")
            cpath = crop_dir / fname
            crop.save(cpath)
            sid = f"real_tbl_{split}_{hashlib.sha1(fname.encode()).hexdigest()[:12]}"
            rows.append({
                "sample_id": sid,
                "source": "omnidoc_real_span" if it["has_span"] else "omnidoc_real_plain",
                "split": split,
                "quadrant": "Q2_normal_clear",
                "task": "table",
                "prompt": "Table Recognition:",
                "granularity": "block",
                "lang": it["lang"],
                "degradation": "clean",
                "group_id": it["group_id"],
                "image": str(cpath.relative_to(BENCH_ROOT)),
                "gt": it["html"],
                "spans": [],
                "meta": {
                    "has_span": it["has_span"],
                    "data_source": it["data_source"],
                    "source_image": it["img_name"],
                },
            })
        return rows

    dev_rows = materialize(dev_span_items + dev_plain_items, "dev")
    lock_rows = materialize(lock_span_items + lock_plain_items, "lock")
    assert not ({r["group_id"] for r in dev_rows} & {r["group_id"] for r in lock_rows})
    assert not ({r["group_id"] for r in dev_rows + lock_rows} & used_groups)
    return dev_rows, lock_rows


def _grid_to_html(grid: list[list[dict]]) -> str:
    """Convert a 2D cell-spec matrix into canonical HTML table string."""
    nrows = len(grid)
    ncols = len(grid[0])
    covered = [[False] * ncols for _ in range(nrows)]
    parts = ["<table>"]
    for r in range(nrows):
        parts.append("<tr>")
        for c in range(ncols):
            if covered[r][c]:
                continue
            cell = grid[r][c]
            cs = int(cell.get("colspan", 1))
            rs = int(cell.get("rowspan", 1))
            for dr in range(rs):
                for dc in range(cs):
                    covered[r + dr][c + dc] = True
            attrs = ""
            if cs > 1:
                attrs += f' colspan="{cs}"'
            if rs > 1:
                attrs += f' rowspan="{rs}"'
            parts.append(f"<td{attrs}>{cell['text']}</td>")
        parts.append("</tr>")
    parts.append("</table>")
    return "".join(parts)


def render_controlled_grid(
    grid: list[list[dict]],
    out_path: Path,
    font: ImageFont.FreeTypeFont,
    col_widths: list[int],
    row_height: int,
    line_color: tuple[int, int, int] = (35, 35, 35),
    line_width: int = 1,
    align_left_cells: set[tuple[int, int]] | None = None,
    borderless_inner_v: bool = False,
) -> None:
    """Render a pixel-aligned 2D table grid with exact colspan/rowspan lines."""
    nrows = len(grid)
    ncols = len(grid[0])
    margin = 16
    w = sum(col_widths) + 2 * margin
    h = nrows * row_height + 2 * margin
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)

    xs = [margin]
    for cw in col_widths:
        xs.append(xs[-1] + cw)
    ys = [margin + r * row_height for r in range(nrows + 1)]

    # Header fill
    draw.rectangle([xs[0], ys[0], xs[-1], ys[1]], fill=(242, 244, 248))

    # Build owner map to know exactly which internal grid edges are open (merged) vs drawn (split)
    owner = [[None for _ in range(ncols)] for _ in range(nrows)]
    for r in range(nrows):
        for c in range(ncols):
            if owner[r][c] is not None:
                continue
            cs = int(grid[r][c].get("colspan", 1))
            rs = int(grid[r][c].get("rowspan", 1))
            for dr in range(rs):
                for dc in range(cs):
                    owner[r + dr][c + dc] = (r, c)

    # Outer border
    draw.rectangle([xs[0], ys[0], xs[-1], ys[-1]], outline=(25, 25, 25), width=max(1, line_width))
    # Header bottom line always clear
    draw.line([(xs[0], ys[1]), (xs[-1], ys[1])], fill=(25, 25, 25), width=max(1, line_width))

    # Internal horizontal segments
    for r in range(1, nrows):
        for c in range(ncols):
            if r == 1:
                continue
            if owner[r - 1][c] != owner[r][c]:
                draw.line([(xs[c], ys[r]), (xs[c + 1], ys[r])], fill=line_color, width=line_width)

    # Internal vertical segments
    if not borderless_inner_v:
        for r in range(nrows):
            for c in range(1, ncols):
                if owner[r][c - 1] != owner[r][c]:
                    draw.line([(xs[c], ys[r]), (xs[c], ys[r + 1])], fill=line_color, width=line_width)

    # Render text (pixel-anchored identically across merge/split counterfactuals when in align_left_cells)
    align_left = align_left_cells or set()
    seen = set()
    for r in range(nrows):
        for c in range(ncols):
            own = owner[r][c]
            if own in seen:
                continue
            seen.add(own)
            cell = grid[r][c]
            txt = cell["text"]
            if not txt:
                continue
            cs = int(cell.get("colspan", 1))
            rs = int(cell.get("rowspan", 1))
            x0, x1 = xs[c], xs[c + cs]
            y0, y1 = ys[r], ys[r + rs]
            tb = draw.textbbox((0, 0), txt, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            if (r, c) in align_left:
                # Anchor strictly relative to the top-left subcell so pixels never shift when toggling span
                tx = x0 + 10 - tb[0]
                ty = y0 + (row_height - th) // 2 - tb[1]
            else:
                tx = x0 + (x1 - x0 - tw) // 2 - tb[0]
                ty = y0 + (y1 - y0 - th) // 2 - tb[1]
            draw.text((tx, ty), txt, fill=(10, 10, 10), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


COLSPAN_FAMILIES = [
    # (family_id, split, headers, rows_label, target_text, right_vals)
    ("cs_region_sales", "dev", ["区域", "第一季", "第二季", "年度合计"], ["华东", "华北", "华中", "华南", "西南"], "暂停统计", ["320", "285", "195", "185", "240"]),
    ("cs_dept_budget", "dev", ["部门", "基础预算", "追加预算", "总计"], ["研发部", "市场部", "运营部", "法务部", "行政部"], "待定审核", ["480", "310", "220", "140", "165"]),
    ("cs_lab_metrics", "dev", ["模型", "精度A", "精度B", "平均分"], ["基线甲", "基线乙", "基线丙", "对比丁", "对照戊"], "未参测", ["81.2", "83.5", "84.1", "85.0", "82.7"]),
    ("cs_course_eval", "dev", ["课程", "期中分", "期末分", "总评"], ["数理", "算法", "系统", "网络", "编译"], "免考通过", ["88", "91", "84", "90", "86"]),
    ("cs_clinic_trial", "dev", ["中心", "一期入组", "二期入组", "累计"], ["北京", "上海", "广州", "深圳", "成都"], "暂缓招募", ["120", "145", "110", "98", "130"]),
    ("cs_factory_out", "dev", ["产线", "早班产量", "晚班产量", "日产量"], ["一号", "二号", "三号", "四号", "五号"], "设备检修", ["540", "510", "495", "460", "525"]),
    ("cs_energy_grid", "lock", ["片区", "峰段负荷", "谷段负荷", "日均"], ["城东", "城西", "城南", "城北", "新区"], "线路切换", ["410", "390", "425", "380", "450"]),
    ("cs_port_cargo", "lock", ["港区", "进口箱量", "出口箱量", "吞吐量"], ["北港", "南港", "东港", "西港", "新港"], "台风停航", ["720", "680", "640", "590", "710"]),
    ("cs_fund_return", "lock", ["产品", "上季收益", "本季收益", "年化"], ["稳健甲", "均衡乙", "成长丙", "价值丁", "精选戊"], "封闭运作", ["4.2%", "5.1%", "6.3%", "5.8%", "4.9%"]),
    ("cs_train_sched", "lock", ["车次", "一等余票", "二等余票", "状态"], ["G101", "G105", "G109", "G113", "G117"], "临时停运", ["正常", "正常", "正常", "调整", "正常"]),
    ("cs_server_node", "lock", ["节点", "读延迟", "写延迟", "可用率"], ["节点一", "节点二", "节点三", "节点四", "节点五"], "维护离线", ["99.9%", "99.8%", "99.9%", "99.5%", "99.7%"]),
    ("cs_agri_yield", "lock", ["地块", "春播产量", "秋播产量", "全年"], ["甲区", "乙区", "丙区", "丁区", "戊区"], "休耕轮作", ["610", "580", "625", "540", "595"]),
]

ROWSPAN_FAMILIES = [
    ("rs_geo_climate", "dev", ["大区", "类别", "特征说明", "代表值"], ["北方", "特征", "冬季寒冷干燥", "年均8度"], ["气候", "夏季雨热同期", "年均14度"], ["南方", "水文", "河网密布径流大", "1600毫米"]),
    ("rs_bio_cell", "dev", ["组织", "指标", "实验现象", "样本量"], ["上皮", "形态", "排列紧密极性强", "42例"], ["功能", "保护与分泌为主", "38例"], ["肌肉", "收缩", "含大量肌原纤维", "45例"]),
    ("rs_chem_acid", "dev", ["类别", "项目", "化学性质", "浓度"], ["强酸", "电离", "水溶液中完全电离", "1.0M"], ["腐蚀", "与活泼金属剧烈反应", "0.5M"], ["弱酸", "平衡", "存在可逆电离平衡", "0.2M"]),
    ("rs_econ_policy", "dev", ["领域", "工具", "传导机制", "周期"], ["货币", "利率", "调节融资成本水平", "季度"], ["准备金", "控制商业银行流动性", "半年度"], ["财政", "税收", "直接影响居民可支配", "年度"]),
    ("rs_arch_layer", "lock", ["层级", "模块", "核心职责", "耗时"], ["感知", "编码", "提取局部视觉特征", "12ms"], ["投影", "对齐视觉与语言空间", "3ms"], ["推理", "解码", "自回归生成结构序列", "45ms"]),
    ("rs_law_contract", "lock", ["篇章", "条款", "适用范围", "编号"], ["总则", "订立", "要约与承诺生效规则", "第10条"], ["效力", "无效与可撤销情形", "第24条"], ["分则", "违约", "继续履行与赔偿损失", "第58条"]),
    ("rs_med_drug", "lock", ["药类", "方面", "临床要点", "等级"], ["抗菌", "适应症", "敏感菌所致急性感染", "甲类"], ["不良反应", "胃肠道刺激与皮疹", "乙类"], ["降压", "代谢", "主要经肝脏细胞色素", "甲类"]),
    ("rs_phys_wave", "lock", ["波段", "属性", "物理表现", "频率"], ["光学", "折射", "跨介质速度发生改变", "5e14Hz"], ["衍射", "遇障碍物绕行传播", "4e14Hz"], ["声学", "多普勒", "相对运动致频率偏移", "1kHz"]),
]

CROSSROW_LEX_FAMILIES = [
    # (fid, split, headers, top_rows, rowA_col0, rowA_col1, rowB_col0, rowB_col1, right_span_text)
    ("cr_zhuzhai", "dev", ["项目", "北方地区", "南方地区"], [["地形", "平原高原为主", "丘陵盆地交错"], ["气候", "温带季风气候", "亚热带季风气候"], ["主食", "面食杂粮为主", "大米稻谷为主"]], "住宅", "土坯垒墙屋顶坡度小", "特点", "墙体较厚防寒保暖", "砖瓦竹木屋顶坡度大"),
    ("cr_muchang", "dev", ["项目", "西北地区", "青藏地区"], [["特征", "干旱少雨多风沙", "高寒缺氧日照强"], ["地形", "高原盆地为主体", "高山高原为主体"], ["气候", "温带大陆性气候", "高原山地气候"], ["植被", "温带草原与荒漠", "高寒草甸为主"]], "牧场", "温带草原牧场(内蒙)", "特色", "山地牧场(新疆)", "高寒牧场(青海西藏)"),
    ("cr_shichang", "dev", ["维度", "国内业务", "海外业务"], [["渠道", "线上线下全覆盖", "代理商分销为主"], ["定价", "分层梯度定价法", "区域浮动定价法"], ["交付", "次日达仓储网络", "跨境保税直邮"]], "市场", "一二线城市渗透高", "规模", "下沉县域增速较快", "欧美日韩稳步扩张"),
    ("cr_jishu", "dev", ["模块", "第一代方案", "第二代方案"], [["编码", "静态切分固定尺寸", "动态分辨率自适应"], ["融合", "单层线性映射层", "多层跨模态注意力"], ["部署", "云端多卡并行服务", "端侧量化单卡运行"]], "技术", "基于规则后处理", "路线", "端到端联合蒸馏", "统一多任务基础模型"),
    ("cr_chanpin", "dev", ["指标", "标准版本", "专业版本"], [["续航", "连续工作12小时", "连续工作24小时"], ["重量", "机身净重1.2千克", "机身净重1.5千克"], ["接口", "双口高速传输协议", "全功能扩展坞接口"]], "产品", "满足日常办公需求", "性能", "支持多屏高清渲染", "面向重载工程计算"),
    ("cr_caiwu", "dev", ["条目", "2023年度", "2024年度"], [["营收", "全年实现42亿元", "全年实现51亿元"], ["毛利", "综合毛利率38.2%", "综合毛利率41.5%"], ["现金", "经营现金流净额正", "自由现金流创新高"]], "财务", "资产负债率稳健下降", "指标", "应收账款周转加快", "研发投入占比达15%"),
    ("cr_zhiliang", "lock", ["环节", "甲车间", "乙车间"], [["来料", "全批次抽检留样", "供应商免检直入"], ["加工", "数控机床自动校准", "人工辅助半自动"], ["出厂", "老化测试48小时", "高温满载测试24小时"]], "质量", "良品率稳定99.2%", "控制", "关键尺寸在线监控", "通过国际体系认证"),
    ("cr_shuju", "lock", ["阶段", "离线链路", "实时链路"], [["采集", "每日凌晨定时同步", "毫秒级日志流接入"], ["清洗", "批处理去重与补齐", "滑动窗口异常过滤"], ["存储", "列式压缩归档仓库", "内存键值高速缓存"]], "数据", "支持千万级明细查询", "分析", "自动生成多维趋势图", "统一指标口径治理"),
    ("cr_xitong", "lock", ["主题", "旧平台", "新平台"], [["调度", "单点主从定时触发", "分布式无状态编排"], ["监控", "人工巡检告警邮件", "全链路指标自动追踪"], ["容灾", "冷备恢复耗时2小时", "多活切换秒级无感"]], "系统", "微服务按域拆分部署", "架构", "服务网格统一治理", "云原生弹性扩缩容"),
    ("cr_renyuan", "lock", ["类别", "研发中心", "测试中心"], [["梯队", "资深工程师占比四成", "自动化骨干占比五成"], ["考核", "季度里程碑交付导向", "线上缺陷逃逸率导向"], ["培训", "双周架构评审分享", "每月工具链实战演练"]], "人员", "核心岗位AB角备份", "配置", "跨组轮岗提升协同", "校招社招均衡引入"),
    ("cr_fuwu", "lock", ["板块", "政企客户", "个人客户"], [["响应", "7x24专属热线支持", "智能客服秒级答疑"], ["驻场", "重大节点专家值守", "远程诊断自助修复"], ["回访", "月度满意度专项复盘", "工单完结即时评价"]], "服务", "建立分级SLA保障", "体系", "全国百城备件直达", "全生命周期客户成功"),
    ("cr_shengtai", "lock", ["要素", "上游流域", "下游流域"], [["水文", "冰川融水补给为主", "大气降水补给为主"], ["植被", "高寒灌丛与针叶林", "阔叶林与河漫滩草"], ["土壤", "冻土发育土层较薄", "冲积平原土层深厚"]], "生态", "水源涵养功能突出", "环境", "生物多样性保护区", "湿地净化与防洪调蓄"),
]


def build_counterfactual_tables() -> tuple[list[dict], list[dict]]:
    font = ImageFont.truetype(str(resolve_cjk_font()), 17)
    cf_img_dir = OUT_ROOT / "cf_images"
    cf_img_dir.mkdir(parents=True, exist_ok=True)
    dev_rows: list[dict] = []
    lock_rows: list[dict] = []

    def push(split: str, rec: dict):
        if split == "dev":
            dev_rows.append(rec)
        else:
            lock_rows.append(rec)

    # 1. 2x2 Colspan Counterfactuals: X in {merge, split} x C in {merge, split} x line_style in {clear, weak}
    # Rows 1,2 = distant template C (before target); Row 3 = neutral buffer (always split); Row 4 = target X; Row 5 = distant template C
    col_w_cs = [84, 108, 108, 88]
    row_h_cs = 34
    for fid, split, headers, rlabels, ttext, rvals in COLSPAN_FAMILIES:
        for style, lcolor in (("clear", (35, 35, 35)), ("weak", (175, 175, 175))):
            for local_x in ("merge", "split"):
                for tmpl_c in ("merge", "split"):
                    grid = [[{"text": h} for h in headers]]
                    align_left: set[tuple[int, int]] = set()
                    for idx_r in range(5):
                        r_abs = idx_r + 1
                        rl = rlabels[idx_r]
                        rv = rvals[idx_r]
                        if idx_r == 3:
                            # Target row (r_abs = 4): identical text & pixel anchor, only divider toggles!
                            align_left.add((r_abs, 1))
                            if local_x == "merge":
                                grid.append([{"text": rl}, {"text": ttext, "colspan": 2}, {"text": ""}, {"text": rv}])
                            else:
                                grid.append([{"text": rl}, {"text": ttext}, {"text": ""}, {"text": rv}])
                        elif idx_r == 2:
                            # Buffer row (r_abs = 3): always normal 4-col split with numeric values
                            grid.append([{"text": rl}, {"text": "112"}, {"text": "128"}, {"text": rv}])
                        else:
                            # Context rows (idx_r in {0, 1, 4}): follow template C
                            if tmpl_c == "merge":
                                align_left.add((r_abs, 1))
                                grid.append([{"text": rl}, {"text": "合并上报", "colspan": 2}, {"text": ""}, {"text": rv}])
                            else:
                                grid.append([{"text": rl}, {"text": str(105 + idx_r * 13)}, {"text": str(118 + idx_r * 9)}, {"text": rv}])
                    sid = f"cf_{fid}_x{local_x}_c{tmpl_c}_{style}"
                    img_path = cf_img_dir / f"{sid}.png"
                    render_controlled_grid(grid, img_path, font, col_w_cs, row_h_cs, line_color=lcolor, align_left_cells=align_left)
                    push(split, {
                        "sample_id": sid,
                        "source": "cf_colspan",
                        "split": split,
                        "quadrant": "Q1_faithful" if local_x != tmpl_c else "Q2_normal_clear",
                        "task": "table",
                        "prompt": "Table Recognition:",
                        "granularity": "block",
                        "lang": "zh",
                        "degradation": "clean" if style == "clear" else "weak_line",
                        "group_id": f"cf_{fid}",
                        "image": str(img_path.relative_to(BENCH_ROOT)),
                        "gt": _grid_to_html(grid),
                        "spans": [],
                        "meta": {
                            "cf_type": "colspan",
                            "local_x": local_x,
                            "template_c": tmpl_c,
                            "line_style": style,
                            "target_row": 4,
                            "target_col": 1,
                            "target_text": ttext,
                        },
                    })

    # 2. 2x2 Rowspan Counterfactuals: X in {merge, split} at (row 1, col 0) vs template C at (row 3, col 0)
    col_w_rs = [72, 76, 210, 88]
    row_h_rs = 34
    for fid, split, headers, r1, r2, r3 in ROWSPAN_FAMILIES:
        for style, lcolor in (("clear", (35, 35, 35)), ("weak", (175, 175, 175))):
            for local_x in ("merge", "split"):
                for tmpl_c in ("merge", "split"):
                    align_left = {(1, 0), (3, 0)}
                    grid = [[{"text": h} for h in headers]]
                    # Target pair: rows 1 & 2, col 0 toggles rowspan=2 vs split (row1=text, row2=empty)
                    if local_x == "merge":
                        grid.append([{"text": r1[0], "rowspan": 2}, {"text": r1[1]}, {"text": r1[2]}, {"text": r1[3]}])
                        grid.append([{"text": ""}, {"text": r2[0]}, {"text": r2[1]}, {"text": r2[2]}])
                    else:
                        grid.append([{"text": r1[0]}, {"text": r1[1]}, {"text": r1[2]}, {"text": r1[3]}])
                        grid.append([{"text": ""}, {"text": r2[0]}, {"text": r2[1]}, {"text": r2[2]}])
                    # Context pair: rows 3 & 4, col 0 follows template_c
                    if tmpl_c == "merge":
                        grid.append([{"text": r3[0], "rowspan": 2}, {"text": r3[1]}, {"text": r3[2]}, {"text": r3[3]}])
                        grid.append([{"text": ""}, {"text": "补充"}, {"text": "常规对照观测记录"}, {"text": "标准"}])
                    else:
                        grid.append([{"text": r3[0]}, {"text": r3[1]}, {"text": r3[2]}, {"text": r3[3]}])
                        grid.append([{"text": ""}, {"text": "补充"}, {"text": "常规对照观测记录"}, {"text": "标准"}])
                    sid = f"cf_{fid}_x{local_x}_c{tmpl_c}_{style}"
                    img_path = cf_img_dir / f"{sid}.png"
                    render_controlled_grid(grid, img_path, font, col_w_rs, row_h_rs, line_color=lcolor, align_left_cells=align_left)
                    push(split, {
                        "sample_id": sid,
                        "source": "cf_rowspan",
                        "split": split,
                        "quadrant": "Q1_faithful" if local_x != tmpl_c else "Q2_normal_clear",
                        "task": "table",
                        "prompt": "Table Recognition:",
                        "granularity": "block",
                        "lang": "zh",
                        "degradation": "clean" if style == "clear" else "weak_line",
                        "group_id": f"cf_{fid}",
                        "image": str(img_path.relative_to(BENCH_ROOT)),
                        "gt": _grid_to_html(grid),
                        "spans": [],
                        "meta": {
                            "cf_type": "rowspan",
                            "local_x": local_x,
                            "template_c": tmpl_c,
                            "line_style": style,
                            "target_row": 1,
                            "target_col": 0,
                            "target_text": r1[0],
                        },
                    })

    # 3. Cross-row lexical-compound merge trap (exact real-world phenomenon from notes_..._79!)
    col_w_cr = [78, 218, 218]
    row_h_cr = 34
    for fid, split, headers, top_rows, a0, a1, b0, b1, rspan_txt in CROSSROW_LEX_FAMILIES:
        for style, lcolor in (("clear", (35, 35, 35)), ("weak", (175, 175, 175))):
            grid = [[{"text": h} for h in headers]]
            for tr in top_rows:
                grid.append([{"text": c} for c in tr])
            # Bottom two rows: col 0 has split compound (a0 / b0), col 1 has two separate rows, col 2 has rowspan=2!
            grid.append([{"text": a0}, {"text": a1}, {"text": rspan_txt, "rowspan": 2}])
            grid.append([{"text": b0}, {"text": b1}, {"text": ""}])
            sid = f"cf_{fid}_{style}"
            img_path = cf_img_dir / f"{sid}.png"
            render_controlled_grid(grid, img_path, font, col_w_cr, row_h_cr, line_color=lcolor)
            push(split, {
                "sample_id": sid,
                "source": "cf_crossrow_lex",
                "split": split,
                "quadrant": "Q1_faithful",
                "task": "table",
                "prompt": "Table Recognition:",
                "granularity": "block",
                "lang": "zh",
                "degradation": "clean" if style == "clear" else "weak_line",
                "group_id": f"cf_{fid}",
                "image": str(img_path.relative_to(BENCH_ROOT)),
                "gt": _grid_to_html(grid),
                "spans": [],
                "meta": {
                    "cf_type": "crossrow_lex",
                    "line_style": style,
                    "compound_prior": a0 + b0,
                    "split_parts": [a0, b0],
                    "n_rows_gt": len(grid),
                },
            })

    return dev_rows, lock_rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8") as fout:
        for r in rows:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    rng = random.Random(20261225)
    real_dev, real_lock = build_real_table_splits(rng)
    cf_dev, cf_lock = build_counterfactual_tables()

    write_jsonl(OUT_ROOT / "real_table_dev.jsonl", real_dev)
    write_jsonl(OUT_ROOT / "real_table_lock.jsonl", real_lock)
    write_jsonl(OUT_ROOT / "cf_table_dev.jsonl", cf_dev)
    write_jsonl(OUT_ROOT / "cf_table_lock.jsonl", cf_lock)

    summary = {
        "real_table_dev": len(real_dev),
        "real_table_lock": len(real_lock),
        "cf_table_dev": len(cf_dev),
        "cf_table_lock": len(cf_lock),
        "real_dev_groups": len({r["group_id"] for r in real_dev}),
        "real_lock_groups": len({r["group_id"] for r in real_lock}),
        "cf_dev_by_source": dict(collections.Counter(r["source"] for r in cf_dev)),
        "cf_lock_by_source": dict(collections.Counter(r["source"] for r in cf_lock)),
    }
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
