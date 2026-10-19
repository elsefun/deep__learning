# -*- coding: utf-8 -*-
"""纯函数工具：算术计算 + 单位换算。

这两个工具跟检索是两种形状：没有 IO、没有模型、没有向量库，就是"输入 → 输出"。
单独放一个文件，是为了让"加一个工具要动哪三处"看得更清楚：
    工具表加一条（说明书） → run_tool 加一个分支（派发） → 实现写在这里（干活）

为什么这类活不该交给模型算（这是 agent 里最反直觉的一条）：
    1.5B 记得住的换算系数就那么几个，其余的它会现编 —— 而且编得很像真的
    （"1 节 ≈ 1.15 km/h" 这种一眼看不出来的错）。
    所以正确姿势是：把表放在代码里，模型只负责把用户的话翻译成
    "把 20 节换成 km/h"，剩下的交给表。
    —— 也就是说，工具的价值往往不在"能做模型做不到的事"，
       而在"把模型爱编的那部分事实挪到模型外面"。

单位别名收得不全也不怕：换算失败时工具会把支持的单位列出来给模型看，
它照着换一个写法重试就行（这一步叫"工具的反馈"）。但【有歧义的别名一律不收】，
比如 nm（既是海里又是纳米）—— 宁可报错，也别猜错了给出一个看着很对的数。
"""
import ast
import math
import operator
import re


# ============================================================================
#  一、单位表
#  每个单位写成一个三元组：(换算到基准单位的系数, 偏移, 别名列表)
#  换算公式：值 → 基准 = 值 * 系数 + 偏移；基准 → 目标 = (基准 - 目标偏移) / 目标系数
#
#  偏移为什么不是全部为 0：因为温度不是"按比例缩放"而是"差一个零点"的关系
#  （0℃ = 273.15K，而 0℃ ≠ 0℉）。这类叫仿射换算，光有系数是算错的：
#  100℃ → 用系数法会得到 "100 * 1 = 100℉"，实际是 212℉。
#  所以统一成"系数 + 偏移"两个参数，温度那条路就自然走通了，不用特判。
# ============================================================================
_DIMENSIONS = {
    "长度": {
        "m":      (1.0,              0.0, ["m", "米", "公尺", "meter", "meters", "metre", "metres"]),
        "km":     (1000.0,           0.0, ["km", "千米", "公里", "kilometer", "kilometers"]),
        "cm":     (0.01,             0.0, ["cm", "厘米"]),
        "mm":     (0.001,            0.0, ["mm", "毫米"]),
        "nmi":    (1852.0,           0.0, ["nmi", "海里", "nauticalmile", "nauticalmiles"]),
        "mi":     (1609.344,         0.0, ["mi", "英里", "mile", "miles"]),
        "ft":     (0.3048,           0.0, ["ft", "英尺", "foot", "feet"]),
        "in":     (0.0254,           0.0, ["in", "英寸", "inch", "inches"]),
        "fathom": (1.8288,           0.0, ["fathom", "fathoms", "英寻", "寻"]),
    },
    "速度": {
        "m/s":  (1.0,                0.0, ["m/s", "米/秒", "米每秒", "mps"]),
        "km/h": (1 / 3.6,            0.0, ["km/h", "千米/小时", "公里/小时", "kmh", "kph"]),
        "kn":   (1852.0 / 3600.0,    0.0, ["kn", "knot", "knots", "节", "海里/小时"]),
        "cm/s": (0.01,               0.0, ["cm/s", "厘米/秒"]),
        "mph":  (0.44704,            0.0, ["mph", "英里/小时"]),
    },
    "质量": {
        "kg": (1.0,                  0.0, ["kg", "千克", "公斤", "kilogram", "kilograms"]),
        "g":  (0.001,                0.0, ["g", "克", "gram", "grams"]),
        "mg": (1e-6,                 0.0, ["mg", "毫克"]),
        "t":  (1000.0,               0.0, ["t", "吨", "公吨", "ton", "tons", "tonne", "tonnes"]),
        "lb": (0.45359237,           0.0, ["lb", "lbs", "磅", "pound", "pounds"]),
    },
    "温度": {
        # 基准是开尔文 K。摄氏的偏移 273.15、华氏的系数 5/9 与偏移 459.67*5/9
        # 都是推导出来的，不是拍脑袋写的 —— 见下面 _self_check 里的验算。
        "K": (1.0,                   0.0,             ["k", "开", "开尔文", "kelvin"]),
        "C": (1.0,                   273.15,          ["c", "℃", "摄氏度", "摄氏", "celsius"]),
        "F": (5 / 9,                 459.67 * 5 / 9,  ["f", "℉", "华氏度", "华氏", "fahrenheit"]),
    },
    "时间": {
        "s":   (1.0,                 0.0,      ["s", "秒", "second", "seconds", "sec"]),
        "min": (60.0,                0.0,      ["min", "分钟", "分", "minute", "minutes"]),
        "h":   (3600.0,              0.0,      ["h", "hr", "小时", "hour", "hours"]),
        "d":   (86400.0,             0.0,      ["d", "天", "日", "day", "days"]),
        "a":   (31557600.0,          0.0,      ["a", "yr", "年", "year", "years"]),   # 儒略年=365.25天
    },
    "面积": {
        "m2":   (1.0,                0.0,      ["m2", "平方米"]),
        "km2":  (1e6,                0.0,      ["km2", "平方千米", "平方公里"]),
        "cm2":  (1e-4,               0.0,      ["cm2", "平方厘米"]),
        "ha":   (10000.0,            0.0,      ["ha", "公顷"]),
        "nmi2": (1852.0 ** 2,        0.0,      ["nmi2", "平方海里"]),
    },
    "体积": {
        "m3":  (1.0,                 0.0,          ["m3", "立方米"]),
        "km3": (1e9,                 0.0,          ["km3", "立方千米", "立方公里"]),
        "L":   (0.001,               0.0,          ["l", "升", "liter", "liters", "litre", "litres"]),
        "mL":  (1e-6,                0.0,          ["ml", "毫升"]),
        "cm3": (1e-6,                0.0,          ["cm3", "立方厘米"]),
        "gal": (0.003785411784,      0.0,          ["gal", "gallon", "gallons", "加仑", "美加仑"]),
    },
    "压力": {
        "Pa":   (1.0,                0.0,   ["pa", "帕", "帕斯卡", "pascal", "pascals"]),
        "kPa":  (1000.0,             0.0,   ["kpa", "千帕"]),
        "hPa":  (100.0,              0.0,   ["hpa", "百帕"]),
        "MPa":  (1e6,                0.0,   ["mpa", "兆帕"]),
        "bar":  (1e5,                0.0,   ["bar", "bars", "巴"]),
        "mbar": (100.0,              0.0,   ["mbar", "毫巴"]),
        # dbar 是海洋学的主力单位：因为海水密度≈1.025，深度 1 米 ≈ 1 分巴，
        # 所以海洋论文里的"1000 dbar"可以直接当"1000 米深"读。
        "dbar": (1e4,                0.0,   ["dbar", "分巴"]),
        "atm":  (101325.0,           0.0,   ["atm", "大气压", "标准大气压", "atmosphere"]),
        "psi":  (6894.757293168,     0.0,   ["psi"]),
        "mmHg": (133.322387415,      0.0,   ["mmhg", "毫米汞柱", "托", "torr"]),
    },
    "比例": {
        # 无量纲的比值。海水的"盐度 35"就是 35‰（= 35 g/kg），所以这几个单位
        # 在海洋语境里很常用。
        # 【故意不收 mg/L】：它看着能当 ppm 用，其实要假设"1 升水重 1 千克"，
        # 而海水密度是 1.025 —— 差 2.5%。带隐藏假设的换算我不做，
        # 要做就得把密度当成一个显式参数传进来（那是另一个工具的事）。
        "1":      (1.0,              0.0,   ["1", "无量纲", "比例"]),
        "%":      (0.01,             0.0,   ["%", "百分比", "百分号"]),
        "permil": (0.001,            0.0,   ["‰", "千分比", "千分号", "psu"]),
        "g/kg":   (0.001,            0.0,   ["g/kg", "克/千克", "盐度单位"]),
        "ppm":    (1e-6,             0.0,   ["ppm", "百万分之一"]),
        "ppb":    (1e-9,             0.0,   ["ppb", "十亿分之一"]),
    },
    "角度": {
        # 角度只收"角分/角秒"的全名，不收裸的"分""秒" —— 那两个在中文里
        # 默认指时间（见"时间"那一栏），收进来会跟时间打架。
        "deg":    (1.0,              0.0,   ["deg", "度", "°", "degree", "degrees"]),
        "rad":    (57.29577951308232, 0.0,  ["rad", "弧度", "radian", "radians"]),
        "arcmin": (1 / 60,           0.0,   ["arcmin", "角分"]),
        "arcsec": (1 / 3600,         0.0,   ["arcsec", "角秒"]),
    },
}


def _normalize_unit(name) -> str:
    """把用户/模型写的单位化成可查的写法。

    模型写单位很随意（"Km/h"、"千米 / 小时"、"m²"、全角"ＫＭ"），
    不归一化的话就得给每个单位准备一堆别名，迟早漏。
    这里统一做四件事：转小写、去掉所有空格、全角转半角、上标数字转普通数字。
    """
    s = str(name).strip().lower()
    s = s.replace(" ", "").replace("　", "")      # 半角空格 + 全角空格
    # 全角字符（！-～ 这个区段）→ 半角：中文输入法下很容易打出全角字母和数字
    s = "".join(chr(ord(c) - 0xFEE0) if 0xFF01 <= ord(c) <= 0xFF5E else c for c in s)
    s = s.replace("³", "3").replace("²", "2")
    return s.rstrip(".")


def _build_index():
    """建"别名 → (量纲, 规范名, 系数, 偏移)"的查表。

    一个别名可能落在多个量纲里（比如 "m" 在别的地方也可能是分钟/英里），
    所以值是【列表】而不是单条 —— 留着让"同量纲匹配"去消歧，而不是互相覆盖。
    """
    index = {}
    for dim, units in _DIMENSIONS.items():
        for canon, (factor, offset, aliases) in units.items():
            for alias in aliases + [canon]:
                index.setdefault(_normalize_unit(alias), []).append(
                    (dim, canon, factor, offset))
    return index


_INDEX = _build_index()


def _supported_hint() -> str:
    """把所有支持的单位列成一行，出错时回给模型看（这是它能自我纠正的唯一线索）。"""
    return "；".join(f"{dim}（{'/'.join(units)}）" for dim, units in _DIMENSIONS.items())


def _resolve(from_unit, to_unit):
    """找出这两个单位共同所在的量纲，返回 (起点, 终点) 两条表项。

    为什么要"共同所在的量纲"而不是各查各的：因为同一个写法可能两义
    （中文的"分"是时间、英文的"m"也可能是分钟），只有能凑到同一个量纲里，
    才说明这一对是自洽的。
    """
    a = _INDEX.get(_normalize_unit(from_unit))
    b = _INDEX.get(_normalize_unit(to_unit))
    if not a:
        raise ValueError(f"不认识这个单位：{from_unit}。目前支持 —— {_supported_hint()}")
    if not b:
        raise ValueError(f"不认识这个单位：{to_unit}。目前支持 —— {_supported_hint()}")
    for x in a:
        for y in b:
            if x[0] == y[0]:
                return x, y
    raise ValueError(
        f"{from_unit} 和 {to_unit} 不是同一个量纲，换不了"
        f"（{from_unit} 是{a[0][0]}，{to_unit} 是{b[0][0]}）")


def _as_float(value) -> float:
    """尽量把模型给的值变成一个数：20 / "20" / "20 节" / "1,852" 都能认。

    为什么放宽：现在只有一跳工具，没有"工具报错 → 模型换个写法重试"的循环，
    参数解析失败就等于这题答不出来。所以宁可多认几种写法，
    也不要为了"严格"把一次能成的调用搞失败。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"value 得是个数字，收到的是 {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    s = value.strip().replace(",", "").replace("，", "")
    m = re.match(r"^[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", s)
    if not m:
        raise ValueError(f"value 得是个数字，收到的是 {value!r}")
    return float(m.group(0))


def _fmt(x) -> str:
    """把数字打成人看的样子：37.040000000000006 → 37.04，浮点毛刺去掉。

    整数型的值一律【原样写全】（1e9 写成 1000000000），不转成科学计数法：
      · 科学计数法会把 30000000 变成 3e+07 —— 精确的整数反而被搞糊了；
      · 而这个数接下来要被模型抄进回答里，短不代表安全，好抄才安全。
    只有非整数才保留 6 位有效数字（够用了，浮点本来也不是精确的）。
    """
    if isinstance(x, int):
        return str(x)
    if not math.isfinite(x):
        raise ValueError("算出来不是有限数（溢出或除以 0 了）")
    if x == int(x) and abs(x) < 1e15:
        return str(int(x))
    return f"{x:.6g}"


def convert_units(value, from_unit, to_unit) -> str:
    """把 value 从 from_unit 换算成 to_unit，返回一句人能读的结果。

    这是工具的函数 —— 出错就抛 ValueError，错误信息里一定带"下次该怎么写"，
    因为这条信息会原样进到模型的上下文里，它是模型唯一的纠正依据。
    """
    v = _as_float(value)
    (dim_a, canon_from, f1, o1), (dim_b, canon_to, f2, o2) = _resolve(from_unit, to_unit)
    result = (v * f1 + o1 - o2) / f2
    return f"{_fmt(v)} {canon_from} = {_fmt(result)} {canon_to}（{dim_a}）"


# ============================================================================
#  二、算术计算（不用 eval）
# ============================================================================
#  为什么不能图省事写 eval(expression)：
#    这个字符串是【模型产出的】，而模型产出的东西是不可信输入。
#    模型哪天吐一句 __import__('os').system('删库命令')，eval 就真的在你机器上执行。
#    这不是吓唬人 —— "用 eval 实现计算器"是 agent 最经典的一个洞，真实项目里翻过车。
#  做法：把式子解析成语法树（ast），然后【只放行】我们认识的节点类型，
#        遇到函数调用/属性访问/变量名/下标……一律拒。数字和四则运算是算不出洞的。
_ALLOWED_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub,
                   ast.Mult: operator.mul, ast.Div: operator.truediv,
                   ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
                   ast.Pow: operator.pow}
_ALLOWED_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}

_MAX_EXPR_CHARS = 200     # 式子长度上限
_MAX_EXPONENT = 1000      # 指数上限：9**9**9 这一下能把 Python 算到天荒地老
_MAX_BITS = 4096          # 中间结果位数上限（约 1200 位十进制）：挡住 (2**1000)**1000 这类


def _check_size(v):
    """中间结果过大/非有限就掐掉。掐的是"能算但会算很久/占满内存"的那种式子。"""
    if isinstance(v, float) and not math.isfinite(v):
        raise ValueError("算出来不是有限数（溢出或除以 0 了）")
    if isinstance(v, int) and v.bit_length() > _MAX_BITS:
        raise ValueError("结果太大了（超过一千位数字），换个写法或先取近似值")


def _eval_node(node):
    """递归求值。认识的节点类型就往下走，不认识的直接抛错。"""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        # 只认数字。True/False 在 Python 里也是数字（bool 是 int 的子类），
        # 但它出现在算式里只可能是模型写歪了，一并拒掉。
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("式子里只能出现数字，不能有文字或别的值")
        return node.value
    if isinstance(node, ast.BinOp):
        op = _ALLOWED_BINOPS.get(type(node.op))
        if op is None:
            raise ValueError("式子里只能用 + - * / // % ** 这几种运算")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"指数太大了（上限 {_MAX_EXPONENT}）")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ValueError("式子里除以 0 了")
        value = op(left, right)
        _check_size(value)
        return value
    if isinstance(node, ast.UnaryOp):
        op = _ALLOWED_UNARY.get(type(node.op))
        if op is None:
            raise ValueError("式子里只能出现正负号这一种单目运算")
        value = op(_eval_node(node.operand))
        _check_size(value)
        return value
    # 剩下的（函数调用 Call、属性 Attribute、变量名 Name、下标 Subscript、
    # 比较 Compare、推导式 Comprehension……）全部落在这里。
    raise ValueError("式子里有不允许的东西：只支持数字和 + - * / // % ** 以及括号")


def calculate(expression) -> str:
    """算一个纯数字式子，返回 "式子 = 结果"。只认数字和四则运算，不认函数和变量。"""
    expr = str(expression).strip()
    if not expr:
        raise ValueError("expression 是空的")
    if len(expr) > _MAX_EXPR_CHARS:
        raise ValueError(f"式子太长了（上限 {_MAX_EXPR_CHARS} 个字符）")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"这个式子读不懂：{expr!r}（{e.msg}）") from e
    value = _eval_node(tree)
    return f"{expr} = {_fmt(value)}"


# ============================================================================
#  三、自检：表里的关键数字对不对（错一个，工具就会稳定地给出错答案）
#  直接运行本文件即可：python agent_tools.py
# ============================================================================
def _self_check():
    cases = [
        # (值, 从, 到, 期望结果) —— 期望值都是常识性的锚点，不是照抄代码算出来的
        ("20", "节", "km/h", "37.04"),          # 1 节 = 1.852 km/h
        ("1", "nmi", "m", "1852"),              # 1 海里 = 1852 米（定义值）
        ("1", "fathom", "m", "1.8288"),         # 1 英寻 = 6 英尺
        ("100", "℃", "℉", "212"),               # 水的沸点：这是温度的锚点
        ("0", "℃", "K", "273.15"),              # 绝对零度关系
        ("-40", "℃", "℉", "-40"),               # 摄氏华氏唯一相等的点
        ("35", "g/kg", "‰", "35"),              # 海水盐度 35 的两种写法
        ("1", "km3", "m3", "1000000000"),       # 立方千米（整数型 → 原样写全）
        ("1000", "dbar", "atm", "98.6923"),     # 海洋学的深度单位
        ("1", "h", "min", "60"),
        ("1", "rad", "deg", "57.2958"),
        ("368000000000", "m3", "km3", "368"),   # 大数换算
    ]
    bad = 0
    for value, src, dst, want in cases:
        got = convert_units(value, src, dst)
        ok = want in got
        print(("  [OK]   " if ok else "  [FAIL] ") + got + ("" if ok else f"   期望含 {want}"))
        bad += 0 if ok else 1

    print("\n--- 错的用法应该报错，并且错误信息里要带上'支持哪些单位' ---")
    errs = [
        (("20", "节", "米"), "量纲"),          # 速度 → 长度
        (("20", "斤", "kg"), "不认识"),        # 没收录的单位
        (("20节", "节", "km/h"), None),        # 值里带单位 —— 这个要能认
        ((None, "节", "km/h"), "数字"),
    ]
    for args, want_in_msg in errs:
        try:
            out = convert_units(*args)
            ok = want_in_msg is None
            print(("  [OK]   " if ok else "  [FAIL] ") + f"{args} → {out}")
            bad += 0 if ok else 1
        except ValueError as e:
            hit = want_in_msg is None or want_in_msg in str(e)
            print(("  [OK]   " if hit and want_in_msg else "  [FAIL] ")
                  + f"{args} → 报错：{str(e)[:60]}")
            bad += 0 if (hit and want_in_msg) else 1

    print("\n--- 计算器：正常的算式 ---")
    for expr, want in [("1+2*3", "7"), ("(1+2)*3", "9"), ("2**10", "1024"),
                       ("360000000/12", "30000000"), ("3.6e8 * 3800", "1368000000000"),
                       ("7//2", "3"), ("-5+2", "-3")]:
        try:
            got = calculate(expr)
            ok = got.endswith(want)
            print(("  [OK]   " if ok else "  [FAIL] ") + got)
            bad += 0 if ok else 1
        except ValueError as e:
            print(f"  [FAIL] {expr} 不该报错却报了：{e}")
            bad += 1

    print("\n--- 计算器：这些是攻击/陷阱，必须被拦住 ---")
    for expr in ["__import__('os').system('calc')",     # 任意代码执行
                 "open('x.txt').read()",                # 读文件
                 "(1).__class__.__bases__",             # 反射逃逸
                 "x + 1",                               # 变量名
                 "[i for i in range(3)]",                # 推导式
                 "1 if 2 else 3",                        # 条件表达式
                 "9**9**9",                             # 指数爆炸
                 "(2**1000)**1000",                     # 位数爆炸
                 "1/0",                                 # 除以 0
                 "import os",                           # 语句（不是表达式）
                 "len('abc')"]:                         # 函数调用
        try:
            out = calculate(expr)
            print(f"  [FAIL] {expr} 竟然算出来了：{out}")
            bad += 1
        except ValueError as e:
            print(f"  [OK]   {expr[:34]:<36} 拦住了：{str(e)[:40]}")

    print("\n" + ("全部通过" if not bad else f"有 {bad} 项没过"))
    return bad


if __name__ == "__main__":
    raise SystemExit(_self_check())
