"""C/C++ CWE vulnerability knowledge base for the VulDetect AI explanation engine.

Provides structured Chinese/English metadata, security impact descriptions, and
actionable remediation patterns for 26 high-frequency C/C++ CWEs. Used by both
the zero-key offline static explanation engine and the OpenAI-compatible LLM
prompt/validation pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class CWEEntry:
    """Structured metadata for a single Common Weakness Enumeration (CWE) entry."""

    cwe_id: str
    name_zh: str
    name_en: str
    category_zh: str
    severity_default: str  # "高危" | "中危" | "低危"
    description_zh: str
    impact_zh: str
    fix_patterns_zh: tuple[str, ...]
    related_cwes: tuple[str, ...] = ()


CWE_DATABASE: dict[str, CWEEntry] = {
    "CWE-119": CWEEntry(
        cwe_id="CWE-119",
        name_zh="内存缓冲区边界操作不当",
        name_en="Improper Restriction of Operations within the Bounds of a Memory Buffer",
        category_zh="内存安全",
        severity_default="高危",
        description_zh="程序在未充分校验缓冲区容量与读写偏移/长度一致性的情况下执行内存访问，可能越过目标缓冲区合法边界。",
        impact_zh="可导致堆/栈内存破坏、信息泄露、程序崩溃，严重时引发任意代码执行。",
        fix_patterns_zh=(
            "确保缓冲区分配/预留容量与后续循环或拷贝上限来源于同一受校验的长度变量。",
            "在所有内存读写原语前显式检查偏移量与长度均处于合法区间 [0, buf_size]。",
        ),
        related_cwes=("CWE-120", "CWE-121", "CWE-122", "CWE-125", "CWE-787"),
    ),
    "CWE-120": CWEEntry(
        cwe_id="CWE-120",
        name_zh="经典缓冲区溢出",
        name_en="Buffer Copy without Checking Size of Input",
        category_zh="内存安全",
        severity_default="高危",
        description_zh="使用 strcpy/strcat/sprintf/gets/无宽限 scanf %s 等不检查目标长度的危险拷贝接口，外部超长输入会直接覆盖相邻内存。",
        impact_zh="覆盖栈帧返回地址或邻近控制数据，极易引发拒绝服务或远程代码执行。",
        fix_patterns_zh=(
            "用 snprintf / strncpy（并强制补 '\\0'）/ fgets / 带字段宽度的 scanf 替换无界字符串函数。",
            "拷贝前校验源长度严格小于目标缓冲区容量（预留 NUL 终止符）。",
        ),
        related_cwes=("CWE-119", "CWE-121", "CWE-787"),
    ),
    "CWE-121": CWEEntry(
        cwe_id="CWE-121",
        name_zh="栈缓冲区溢出",
        name_en="Stack-based Buffer Overflow",
        category_zh="内存安全",
        severity_default="高危",
        description_zh="向固定大小的栈上局部数组（或基于过小栈缓冲区的 placement new 对象）写入超出其容量的字节数据。",
        impact_zh="破坏局部变量、保存的帧指针与函数返回地址，可导致控制流劫持或立即崩溃。",
        fix_patterns_zh=(
            "严格保证目标栈数组容量不小于写入对象或源数据长度（例如使用 sizeof(TargetType) 或静态断言校验）。",
            "对局部栈数组的拷贝/格式化一律使用 sizeof(dst) 作为上限参数。",
        ),
        related_cwes=("CWE-119", "CWE-120", "CWE-787"),
    ),
    "CWE-122": CWEEntry(
        cwe_id="CWE-122",
        name_zh="堆缓冲区溢出",
        name_en="Heap-based Buffer Overflow",
        category_zh="内存安全",
        severity_default="高危",
        description_zh="向 malloc/calloc/new 分配的堆内存写入超过实际申请字节数的数据，或因分配大小计算不足导致后续写入越界。",
        impact_zh="破坏堆管理器元数据或相邻堆对象虚表/函数指针，引发崩溃或堆利用攻击。",
        fix_patterns_zh=(
            "确保堆分配大小计算无整数溢出且涵盖所有写入字节与末尾终止符。",
            "将堆缓冲区实际容量随指针一同传递并在拷贝/索引前强制比对。",
        ),
        related_cwes=("CWE-119", "CWE-190", "CWE-787"),
    ),
    "CWE-125": CWEEntry(
        cwe_id="CWE-125",
        name_zh="缓冲区越界读",
        name_en="Out-of-bounds Read",
        category_zh="内存安全",
        severity_default="高危",
        description_zh="在未验证剩余可读字节数、偏移量或数组下标合法性的情况下读取缓冲区外内存（包括边界检查分支遗漏 return 导致的继续读取）。",
        impact_zh="导致敏感堆/栈内存信息泄露，或在触及未映射内存页时引发段错误崩溃（DoS）。",
        fix_patterns_zh=(
            "在固定偏移解引用或无边界检查读取宏（如 AV_RL*/bytestream2_get_*u）前校验剩余字节数足够。",
            "确保 EOF/长度不足检查分支正确执行 return 或错误处理跳转，避免控制流穿透。",
        ),
        related_cwes=("CWE-119", "CWE-193"),
    ),
    "CWE-787": CWEEntry(
        cwe_id="CWE-787",
        name_zh="缓冲区越界写",
        name_en="Out-of-bounds Write",
        category_zh="内存安全",
        severity_default="高危",
        description_zh="通过 memcpy/memmove/数组下标写/指针偏移写向目标缓冲区合法边界之外写入数据。",
        impact_zh="直接破坏程序内存状态、函数指针或控制流结构，属于高危可利用漏洞。",
        fix_patterns_zh=(
            "在 memcpy/memmove/下标写入前同时校验非负性与上界：0 <= len && (size_t)len <= dst_capacity。",
            "对由外部参数驱动的写入循环同步校验目标缓冲区容量。",
        ),
        related_cwes=("CWE-119", "CWE-120", "CWE-121", "CWE-122", "CWE-193"),
    ),
    "CWE-193": CWEEntry(
        cwe_id="CWE-193",
        name_zh="差一边界错误",
        name_en="Off-by-one Error",
        category_zh="边界校验",
        severity_default="高危",
        description_zh="循环终止条件误用 <= 或上界防护误用 > MAX（应为 >= MAX），导致边界值恰好越界访问 1 个元素。",
        impact_zh="触发单字节或单元素越界读/写，可能覆盖邻接变量、NUL 终止符或引发崩溃。",
        fix_patterns_zh=(
            "将长度为 N 的数组下标防护条件修正为 idx < 0 || idx >= N。",
            "将遍历长度为 N 的循环条件修正为 i < N，避免 i == N 时越界。",
        ),
        related_cwes=("CWE-125", "CWE-787", "CWE-119"),
    ),
    "CWE-190": CWEEntry(
        cwe_id="CWE-190",
        name_zh="整数溢出或回绕",
        name_en="Integer Overflow or Wraparound",
        category_zh="数值安全",
        severity_default="高危",
        description_zh="未对外部输入的计数、长度或乘加运算结果进行上界校验，算术溢出后可能导致极小内存分配或错误循环次数。",
        impact_zh="常演变为堆缓冲区溢出（分配过小但写入过大）、超大内存消耗或逻辑绕过。",
        fix_patterns_zh=(
            "执行乘法/加法前用除法或内置溢出检查（如 a > SIZE_MAX / b 或 __builtin_mul_overflow）校验上界。",
            "对来自外部输入流的条目计数设置合理的业务最大上限后再调用 calloc/malloc。",
        ),
        related_cwes=("CWE-191", "CWE-122", "CWE-400"),
    ),
    "CWE-191": CWEEntry(
        cwe_id="CWE-191",
        name_zh="整数下溢",
        name_en="Integer Underflow",
        category_zh="数值安全",
        severity_default="中危",
        description_zh="减法运算（如 length - header_size）未校验被减数不小于减数，或有符号负数隐式转换为 size_t 无符号大整数。",
        impact_zh="产生极大无符号长度值并传入 memcpy/skip/malloc，引发越界读写或死循环。",
        fix_patterns_zh=(
            "在执行 a - b 前显式校验 a >= b；有符号长度传入无符号接口前必须校验 len >= 0。",
            "统一使用 size_t 并避免有符号与无符号整数混用比较。",
        ),
        related_cwes=("CWE-190", "CWE-787", "CWE-125"),
    ),
    "CWE-369": CWEEntry(
        cwe_id="CWE-369",
        name_zh="除零错误",
        name_en="Divide By Zero",
        category_zh="数值安全",
        severity_default="中危",
        description_zh="除法（/）或取模（%）运算的分母来自未经零值检查的变量或外部输入。",
        impact_zh="运行时触发 SIGFPE 算术异常导致进程异常终止（拒绝服务）。",
        fix_patterns_zh=(
            "在执行除法或取模运算前显式校验除数 != 0（若要求正数则校验 > 0）。",
            "对于畸形输入返回错误码而非直接参与算术运算。",
        ),
        related_cwes=("CWE-20",),
    ),
    "CWE-415": CWEEntry(
        cwe_id="CWE-415",
        name_zh="双重释放",
        name_en="Double Free",
        category_zh="内存生命周期",
        severity_default="高危",
        description_zh="同一堆指针或资源句柄在未重新分配且未置 NULL 的情况下被连续释放两次（含自定义 *_free 封装函数）。",
        impact_zh="破坏堆空闲链表（freelist）结构，可导致程序崩溃或被构造为任意内存写漏洞。",
        fix_patterns_zh=(
            "每次调用 free/delete 后立即将指针置为 NULL，消除重复释放风险。",
            "统一清理出口（如 goto cleanup）并删除冗余的第二次释放调用。",
        ),
        related_cwes=("CWE-416", "CWE-401"),
    ),
    "CWE-416": CWEEntry(
        cwe_id="CWE-416",
        name_zh="释放后使用",
        name_en="Use After Free",
        category_zh="内存生命周期",
        severity_default="高危",
        description_zh="堆内存释放（free/delete）后未清空悬垂指针，后续代码继续解引用或将其传入其他函数使用。",
        impact_zh="读取或篡改已被重新分配的对象内存，可导致数据损坏、崩溃或任意代码执行。",
        fix_patterns_zh=(
            "释放对象后立即将所有别名指针置为 NULL，并在后续访问前判空。",
            "调整资源生命周期，确保所有读写操作在释放前完成。",
        ),
        related_cwes=("CWE-415", "CWE-476"),
    ),
    "CWE-476": CWEEntry(
        cwe_id="CWE-476",
        name_zh="空指针解引用",
        name_en="NULL Pointer Dereference",
        category_zh="内存生命周期",
        severity_default="中危",
        description_zh="malloc/calloc/realloc/strdup/fopen 等可能返回 NULL 的调用后未判空即直接解引用或传递给内存操作函数。",
        impact_zh="内存耗尽或打开失败时触发段错误（SIGSEGV），导致服务崩溃。",
        fix_patterns_zh=(
            "紧随分配或获取指针语句之后检查 if (ptr == NULL)，清理已分配资源并返回错误码。",
            "对函数入口可空指针参数执行前置 NULL 防护。",
        ),
        related_cwes=("CWE-252", "CWE-416"),
    ),
    "CWE-401": CWEEntry(
        cwe_id="CWE-401",
        name_zh="内存泄漏",
        name_en="Missing Release of Memory after Effective Lifetime",
        category_zh="资源管理",
        severity_default="低危",
        description_zh="动态分配的堆内存在异常返回分支或函数结束前未被释放且未转移所有权。",
        impact_zh="长期运行的服务内存持续增长，最终触发 OOM 拒绝服务。",
        fix_patterns_zh=(
            "在每条错误返回路径中释放已分配堆内存，或采用集中 goto out 清理标签 / C++ RAII 智能指针。",
        ),
        related_cwes=("CWE-772", "CWE-400"),
    ),
    "CWE-772": CWEEntry(
        cwe_id="CWE-772",
        name_zh="资源句柄未释放",
        name_en="Missing Release of Resource after Effective Lifetime",
        category_zh="资源管理",
        severity_default="低危",
        description_zh="文件描述符、FILE* 流、锁或套接字等系统资源在异常退出路径上未被关闭/释放。",
        impact_zh="耗尽进程文件描述符表或引发死锁，造成系统不可用。",
        fix_patterns_zh=(
            "确保所有分支（含错误提前返回）均成对调用 fclose/close/unlock。",
        ),
        related_cwes=("CWE-401", "CWE-400"),
    ),
    "CWE-134": CWEEntry(
        cwe_id="CWE-134",
        name_zh="格式化字符串漏洞",
        name_en="Use of Externally-Controlled Format String",
        category_zh="注入与格式安全",
        severity_default="高危",
        description_zh="将非常量字符串变量直接作为 printf/fprintf/sprintf/snprintf/syslog 的格式串参数传入。",
        impact_zh="攻击者可通过 %x/%p/%s/%n 泄露栈内存内容甚至改写任意内存地址。",
        fix_patterns_zh=(
            "始终使用常量字面量作为格式串，例如将 printf(msg) 改为 printf(\"%s\", msg)。",
        ),
        related_cwes=("CWE-20",),
    ),
    "CWE-78": CWEEntry(
        cwe_id="CWE-78",
        name_zh="操作系统命令注入",
        name_en="Improper Neutralization of Special Elements used in an OS Command",
        category_zh="注入安全",
        severity_default="高危",
        description_zh="将包含外部/未净化输入的命令字符串直接传入 system/popen 等调用 Shell 解释器的接口。",
        impact_zh="攻击者可注入分号、管道符或反引号执行任意操作系统命令，完全控制主机。",
        fix_patterns_zh=(
            "避免调用 system/popen，改用 execve/posix_spawn 传递参数数组以绕过 Shell 解析。",
            "若必须传递外部参数，实施严格字符白名单校验（仅允许字母数字等安全字符）。",
        ),
        related_cwes=("CWE-20",),
    ),
    "CWE-22": CWEEntry(
        cwe_id="CWE-22",
        name_zh="路径遍历",
        name_en="Improper Limitation of a Pathname to a Restricted Directory",
        category_zh="文件系统安全",
        severity_default="高危",
        description_zh="直接拼接外部输入构造文件路径并传入 fopen/open/unlink 等文件操作函数，未过滤 '../' 或校验规范化目录前缀。",
        impact_zh="攻击者可越权读取、篡改或删除根目录之外的任意敏感系统文件。",
        fix_patterns_zh=(
            "拒绝包含 '..'、绝对路径前缀或路径分隔符的不可信文件名。",
            "使用 realpath() 规范化目标路径并验证其前缀严格落在允许基目录内。",
        ),
        related_cwes=("CWE-20",),
    ),
    "CWE-362": CWEEntry(
        cwe_id="CWE-362",
        name_zh="并发竞态条件",
        name_en="Concurrent Execution using Shared Resource with Improper Synchronization",
        category_zh="并发与状态安全",
        severity_default="中危",
        description_zh="对共享状态（如进程级 umask、文件系统检查与打开 TOCTOU、全局临时文件名）缺乏原子性或同步保护。",
        impact_zh="并发执行窗口内引发权限泄露、符号链接劫持或数据不一致。",
        fix_patterns_zh=(
            "避免修改进程全局状态（如 umask(0)），改用原子系统调用（如 O_CREAT|O_EXCL、openat、mkstemp）。",
            "消除 access/stat 后再 open 的 TOCTOU 窗口，改为先打开句柄再通过 fstat 校验。",
        ),
        related_cwes=("CWE-275",),
    ),
    "CWE-275": CWEEntry(
        cwe_id="CWE-275",
        name_zh="权限与访问掩码缺陷",
        name_en="Permission Issues",
        category_zh="权限安全",
        severity_default="高危",
        description_zh="临时清零进程全局 umask（如 umask(0)）或以过于宽松的权限位创建文件/目录。",
        impact_zh="多线程环境下并发创建的文件失去权限掩码保护，造成非预期全局可读写权限泄露。",
        fix_patterns_zh=(
            "移除 umask(0) 调用，直接传入标准权限位（如 0777）交由内核原子应用当前进程 umask。",
        ),
        related_cwes=("CWE-362",),
    ),
    "CWE-617": CWEEntry(
        cwe_id="CWE-617",
        name_zh="可达断言触发拒绝服务",
        name_en="Reachable Assertion",
        category_zh="可用性与健壮性",
        severity_default="中危",
        description_zh="在生产路径中使用 assert() 校验可能受外部输入影响的条件，畸形输入可触发 abort() 终止进程。",
        impact_zh="攻击者可构造特定输入使服务端/虚拟机进程崩溃（DoS）。",
        fix_patterns_zh=(
            "将受外部输入影响的 assert() 替换为显式条件判断并返回错误码，仅将 assert 用于内部不变量。",
        ),
        related_cwes=("CWE-20", "CWE-400"),
    ),
    "CWE-835": CWEEntry(
        cwe_id="CWE-835",
        name_zh="无限循环 / 拒绝服务",
        name_en="Loop with Unreachable Exit Condition ('Infinite Loop')",
        category_zh="可用性与健壮性",
        severity_default="高危",
        description_zh="循环推进步长在边界条件下可能退化为 0（例如对齐取模 num %= align 归零后执行 bytes -= num）或缺少可到达的退出条件。",
        impact_zh="导致线程/协程卡死并持续占用 CPU，引发严重拒绝服务。",
        fix_patterns_zh=(
            "在对齐取模或步长计算后校验步长 > 0，步长为 0 时立即终止或回退至安全分片。",
            "为所有依赖外部状态推进的 while/for 循环增加单调推进断言或最大迭代次数限制。",
        ),
        related_cwes=("CWE-400", "CWE-190"),
    ),
    "CWE-400": CWEEntry(
        cwe_id="CWE-400",
        name_zh="无限制资源消耗",
        name_en="Uncontrolled Resource Consumption",
        category_zh="可用性与健壮性",
        severity_default="中危",
        description_zh="直接使用外部输入控制内存分配规模或循环迭代次数，未施加合理上限约束。",
        impact_zh="恶意构造超大计数字段可耗尽内存或 CPU，造成拒绝服务。",
        fix_patterns_zh=(
            "对来自外部报文/文件头的计数和分配尺寸实施严格上限检查后再分配或迭代。",
        ),
        related_cwes=("CWE-190", "CWE-835"),
    ),
    "CWE-20": CWEEntry(
        cwe_id="CWE-20",
        name_zh="输入与状态校验不当",
        name_en="Improper Input Validation",
        category_zh="输入验证",
        severity_default="中危",
        description_zh="未正确验证外部输入字段的取值范围、结构完整性或重复初始化状态（例如仅用容器 !empty() 判断重入导致零元素输入绕过）。",
        impact_zh="可导致状态机绕过、逻辑错误或进一步触发内存越界与拒绝服务。",
        fix_patterns_zh=(
            "对所有外部参数实施白名单/上下界验证；使用独立布尔状态标志而非容器非空判定防重入。",
        ),
        related_cwes=("CWE-119", "CWE-190", "CWE-369"),
    ),
    "CWE-252": CWEEntry(
        cwe_id="CWE-252",
        name_zh="返回值未检查",
        name_en="Unchecked Return Value",
        category_zh="错误处理",
        severity_default="中危",
        description_zh="忽略可能失败的关键函数（如地址翻译、I/O 读取、权限切换、加锁或输出参数填充函数）的错误返回值。",
        impact_zh="调用失败时程序继续使用无效状态或未初始化的输出变量，引发安全绕过或信息泄露。",
        fix_patterns_zh=(
            "捕获并判断关键调用的返回值，失败时立即执行错误恢复并返回错误码。",
        ),
        related_cwes=("CWE-457", "CWE-476"),
    ),
    "CWE-457": CWEEntry(
        cwe_id="CWE-457",
        name_zh="使用未初始化变量",
        name_en="Use of Uninitialized Variable",
        category_zh="内存安全",
        severity_default="中危",
        description_zh="局部变量声明时未初始化，且依赖可能失败的子函数通过输出指针赋值，失败路径下直接使用或返回将读取栈上残留垃圾数据。",
        impact_zh="导致未定义行为、栈内存敏感信息泄露或错误控制流判断。",
        fix_patterns_zh=(
            "声明局部变量时赋予明确默认值（如 = 0），并严格校验负责填充该变量的调用返回值。",
        ),
        related_cwes=("CWE-252",),
    ),
}

_CWE_NUM_RE = re.compile(r"(\d+)")


def normalize_cwe_id(cwe_id: str | None) -> str | None:
    """Normalize inputs like ``'787'``, ``'cwe-787'``, ``'CWE-787'`` -> ``'CWE-787'``."""
    if not cwe_id:
        return None
    m = _CWE_NUM_RE.search(str(cwe_id))
    if not m:
        return None
    return f"CWE-{int(m.group(1))}"


def get_cwe(cwe_id: str | None) -> CWEEntry | None:
    """Look up a CWE entry by normalized ID."""
    norm = normalize_cwe_id(cwe_id)
    if norm is None:
        return None
    return CWE_DATABASE.get(norm)


def format_cwe_name(cwe_id: str, fallback_name: str = "") -> str:
    """Return the Chinese CWE title from the knowledge base or ``fallback_name``."""
    entry = get_cwe(cwe_id)
    if entry is not None:
        return entry.name_zh
    return fallback_name or str(cwe_id)


def list_cwes() -> list[CWEEntry]:
    """Return all CWE entries sorted numerically by CWE ID."""
    return sorted(
        CWE_DATABASE.values(),
        key=lambda e: int(e.cwe_id.split("-")[1]),
    )
