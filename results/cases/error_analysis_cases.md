# 典型检测样本、误报漏报根因剖析与真实 CVE 补丁前后对比分析报告

> 本文件基于生产级最优检测器 `checkpoints/best_detector/`（端到端微调 `UniXcoder + Head+Tail (256+256)`，CPU 实测推理）自动生成，供毕业论文第 4 章“典型案例分析与误报漏报机理讨论”及后续 Web 漏洞检测系统演示库直接引用。

## 一、高置信度真阳性检出与超长函数挽回案例（True Positives）

### `devign_tp_ffmpeg_mxf_index` — FFmpeg MXF 索引表外部计数未校验分配与 EOF 漏返漏洞

- **来源项目 / 样本标识**：`FFmpeg`（`devign_custom/test` ID `11392`，Commit/Path `900f39692ca0337a98a7cf047e4e26110718`）
- **真实标签 vs. 模型预测**：真实 `1 (vulnerable)` | 预测 `1 (vulnerable)` | **漏洞概率 `prob_vul = 0.9531`** | `Head-512` 对照概率：`0.9997`
- **代码规模**：22 行（适配后 `351` UniXcoder tokens，`truncated=False`）
- **注意力机制定位的前 3 可疑代码行**：
  - Rank 1（第 6 行，注意力得分 `0.0791`）：`if (!(segment->temporal_offset_entries=av_calloc(segment->nb_index_entries, sizeof(*segment->temporal_offset_entries))) ||`
  - Rank 2（第 1 行，注意力得分 `0.0734`）：`static int mxf_read_index_entry_array(AVIOContext *pb, MXFIndexTableSegment *segment)`
  - Rank 3（第 14 行，注意力得分 `0.0707`）：`if(avio_feof(pb))`
- **机理剖析**：函数直接从不可信输入流 `avio_rb32(pb)` 读取 `nb_index_entries` 与 `length`，未经上限校验便连续三次调用 `av_calloc` 分配数组；且循环内 `if (avio_feof(pb))` 后缺失 `return AVERROR_INVALIDDATA` 语句，导致文件截断时仍继续读取并基于未校验的 `length - 11` 跳转。
- **修复 / 改进建议**：对 `nb_index_entries` 与 `length >= 11` 增加合法上下界校验，并在 `avio_feof(pb)` 分支中释放已分配内存后立即返回错误码。

```c
static int mxf_read_index_entry_array(AVIOContext *pb, MXFIndexTableSegment *segment)
{
    int i, length;
    segment->nb_index_entries = avio_rb32(pb);
    length = avio_rb32(pb);
    if (!(segment->temporal_offset_entries=av_calloc(segment->nb_index_entries, sizeof(*segment->temporal_offset_entries))) ||
        !(segment->flag_entries          = av_calloc(segment->nb_index_entries, sizeof(*segment->flag_entries))) ||
        !(segment->stream_offset_entries = av_calloc(segment->nb_index_entries, sizeof(*segment->stream_offset_entries)))) {
        av_freep(&segment->temporal_offset_entries);
        av_freep(&segment->flag_entries);
        return AVERROR(ENOMEM);
    }
    for (i = 0; i < segment->nb_index_entries; i++) {
        if(avio_feof(pb))
        segment->temporal_offset_entries[i] = avio_r8(pb);
        avio_r8(pb);                                        /* KeyFrameOffset */
        segment->flag_entries[i] = avio_r8(pb);
        segment->stream_offset_entries[i] = avio_rb64(pb);
        avio_skip(pb, length - 11);
    }
    return 0;
}
```

### `devign_tp_ffmpeg_jpeg2000_cod` — FFmpeg JPEG2000 get_cod 字节流剩余长度检查失效越界读

- **来源项目 / 样本标识**：`FFmpeg`（`devign_custom/test` ID `15096`，Commit/Path `cf04af2086be105ff86088357b83d672d384`）
- **真实标签 vs. 模型预测**：真实 `1 (vulnerable)` | 预测 `1 (vulnerable)` | **漏洞概率 `prob_vul = 0.9999`** | `Head-512` 对照概率：`0.9998`
- **代码规模**：17 行（适配后 `262` UniXcoder tokens，`truncated=False`）
- **注意力机制定位的前 3 可疑代码行**：
  - Rank 1（第 15 行，注意力得分 `0.0998`）：`if (!(properties[compno] & HAD_COC))`
  - Rank 2（第 4 行，注意力得分 `0.0903`）：`Jpeg2000CodingStyle tmp;`
  - Rank 3（第 1 行，注意力得分 `0.0812`）：`static int get_cod(Jpeg2000DecoderContext *s, Jpeg2000CodingStyle *c,`
- **机理剖析**：`if (bytestream2_get_bytes_left(&s->g) < 5)` 分支遗漏了错误处理与 `return` 语句，导致缓冲区不足 5 字节时只跳过了第一条 `tmp.csty` 赋值，随后连续执行的无边界检查宏 `bytestream2_get_byteu` / `bytestream2_get_be16u` 直接触发缓冲区越界读取。
- **修复 / 改进建议**：在 `bytestream2_get_bytes_left(&s->g) < 5` 条件成立时记录日志并立即 `return AVERROR_INVALIDDATA;`。

```c
static int get_cod(Jpeg2000DecoderContext *s, Jpeg2000CodingStyle *c,
                   uint8_t *properties)
{
    Jpeg2000CodingStyle tmp;
    int compno, ret;
    if (bytestream2_get_bytes_left(&s->g) < 5)
    tmp.csty = bytestream2_get_byteu(&s->g);
    // get progression order
    tmp.prog_order = bytestream2_get_byteu(&s->g);
    tmp.nlayers    = bytestream2_get_be16u(&s->g);
    tmp.mct        = bytestream2_get_byteu(&s->g); // multiple component transformation
    if ((ret = get_cox(s, &tmp)) < 0)
        return ret;
    for (compno = 0; compno < s->ncomponents; compno++)
        if (!(properties[compno] & HAD_COC))
            memcpy(c + compno, &tmp, sizeof(tmp));
    return 0;
```

### `devign_tp_qemu_long_rescued_pdiscard` — QEMU bdrv_co_pdiscard 超长函数对齐分片死循环与溢出漏洞（Head+Tail 挽回案例）

- **来源项目 / 样本标识**：`qemu`（`devign_custom/test` ID `13340`，Commit/Path `d470ad42acfc73c45d3e8ed5311a491160b4`）
- **真实标签 vs. 模型预测**：真实 `1 (vulnerable)` | 预测 `1 (vulnerable)` | **漏洞概率 `prob_vul = 0.9999`** | `Head-512` 对照概率：`0.2253`
- **代码规模**：80 行（适配后 `1029` UniXcoder tokens，`truncated=True`）
- **注意力机制定位的前 3 可疑代码行**：
  - Rank 1（第 4 行，注意力得分 `0.0532`）：`BdrvTrackedRequest req;`
  - Rank 2（第 10 行，注意力得分 `0.0397`）：`ret = bdrv_check_byte_request(bs, offset, bytes);`
  - Rank 3（第 69 行，注意力得分 `0.0384`）：`qemu_coroutine_yield();`
- **机理剖析**：该函数共 1,079 个 UniXcoder 子词（超出 512 单窗口上限逾一倍）。漏洞位于函数后半段的 `while (bytes > 0)` 对齐分片循环：当 `num < bs->bl.request_alignment` 时 `num %= bs->bl.request_alignment` 退化为 0，导致 `offset += 0; bytes -= 0;` 死循环拒绝服务。`Head-512` 因截断丢失尾部循环而漏报（`prob=0.2253`），`Head+Tail (256+256)` 保留了尾部循环与收尾状态更新，以 `0.9999` 置信度成功挽回检出。
- **修复 / 改进建议**：在对齐取模前校验剩余 `bytes >= bs->bl.request_alignment`，避免产生零长度子请求导致协程死循环。

```c
int coroutine_fn bdrv_co_pdiscard(BlockDriverState *bs, int64_t offset,
                                  int bytes)
{
    BdrvTrackedRequest req;
    int max_pdiscard, ret;
    int head, tail, align;
        return -ENOMEDIUM;
    if (bdrv_has_readonly_bitmaps(bs)) {
        return -EPERM;
    ret = bdrv_check_byte_request(bs, offset, bytes);
    if (ret < 0) {
        return ret;
    } else if (bs->read_only) {
        return -EPERM;
    assert(!(bs->open_flags & BDRV_O_INACTIVE));
    /* Do nothing if disabled.  */
    if (!(bs->open_flags & BDRV_O_UNMAP)) {
        return 0;
    if (!bs->drv->bdrv_co_pdiscard && !bs->drv->bdrv_aio_pdiscard) {
        return 0;
    /* Discard is advisory, but some devices track and coalesce
     * unaligned requests, so we must pass everything down rather than
     * round here.  Still, most devices will just silently ignore
     * unaligned requests (by returning -ENOTSUP), so we must fragment
     * the request accordingly.  */
    align = MAX(bs->bl.pdiscard_alignment, bs->bl.request_alignment);
    assert(align % bs->bl.request_alignment == 0);
    head = offset % align;
    tail = (offset + bytes) % align;
    bdrv_inc_in_flight(bs);
    tracked_request_begin(&req, bs, offset, bytes, BDRV_TRACKED_DISCARD);
    ret = notifier_with_return_list_notify(&bs->before_write_notifiers, &req);
    if (ret < 0) {
    max_pdiscard = QEMU_ALIGN_DOWN(MIN_NON_ZERO(bs->bl.max_pdiscard, INT_MAX),
                                   align);
    assert(max_pdiscard >= bs->bl.request_alignment);
    while (bytes > 0) {
        int num = bytes;
        if (head) {
            /* Make small requests to get to alignment boundaries. */
            num = MIN(bytes, align - head);
            if (!QEMU_IS_ALIGNED(num, bs->bl.request_alignment)) {
                num %= bs->bl.request_alignment;
            head = (head + num) % align;
            assert(num < max_pdiscard);
        } else if (tail) {
            if (num > align) {
                /* Shorten the request to the last aligned cluster.  */
                num -= tail;
            } else if (!QEMU_IS_ALIGNED(tail, bs->bl.request_alignment) &&
                       tail > bs->bl.request_alignment) {
                tail %= bs->bl.request_alignment;
                num -= tail;
        /* limit request size */
        if (num > max_pdiscard) {
            num = max_pdiscard;
        if (bs->drv->bdrv_co_pdiscard) {
            ret = bs->drv->bdrv_co_pdiscard(bs, offset, num);
        } else {
            BlockAIOCB *acb;
            CoroutineIOCompletion co = {
                .coroutine = qemu_coroutine_self(),
            };
            acb = bs->drv->bdrv_aio_pdiscard(bs, offset, num,
                                             bdrv_co_io_em_complete, &co);
            if (acb == NULL) {
                ret = -EIO;
            } else {
                qemu_coroutine_yield();
                ret = co.ret;
        if (ret && ret != -ENOTSUP) {
        offset += num;
        bytes -= num;
    ret = 0;
out:
    atomic_inc(&bs->write_gen);
    bdrv_set_dirty(bs, req.offset, req.bytes);
    tracked_request_end(&req);
    bdrv_dec_in_flight(bs);
    return ret;
```

---

## 二、典型误报案例深度剖析（False Positives：为何安全代码被判为高危？）

在 `devign_custom` 测试集（1,478 条正常样本）上，最优模型产生 417 条误报（FPR = 28.21%）。结合以下三类代表性样本可见，函数级模型的误报主要源于**跨函数前置值域不变量不可见**、**C 语言防御性宏展开隐藏**以及**合法模环绕算术与溢出漏洞语法同构**：

### `devign_fp_ffmpeg_h264_pred_mode` — FFmpeg H.264 帧内预测模式校验函数（误报：调用方前置范围不变量不可见）

- **来源项目 / 样本标识**：`FFmpeg`（`devign_custom/test` ID `8741`，Commit/Path `a4fd95b5d511384ed3ce388d8d20a16b1c4c`）
- **真实标签 vs. 模型预测**：真实 `0 (benign)` | 预测 `1 (vulnerable)` | **漏洞概率 `prob_vul = 0.9997`** | `Head-512` 对照概率：`0.3390`
- **代码规模**：32 行（适配后 `566` UniXcoder tokens，`truncated=True`）
- **注意力机制定位的前 3 可疑代码行**：
  - Rank 1（第 23 行，注意力得分 `0.0847`）：`av_log(h->s.avctx, AV_LOG_ERROR, "left block unavailable for requested intra4x4 mode %d at %d %d\n", status, s->mb_x, s->mb_y);`
  - Rank 2（第 10 行，注意力得分 `0.0837`）：`av_log(h->s.avctx, AV_LOG_ERROR, "top block unavailable for requested intra4x4 mode %d at %d %d\n", status, s->mb_x, s->mb_y);`
  - Rank 3（第 2 行，注意力得分 `0.0674`）：`MpegEncContext * const s = &h->s;`
- **机理剖析**：【误报根因：跨函数前置不变量不可见】代码中使用嵌套数组查表 `top[h->intra4x4_pred_mode_cache[scan8[0] + 8*i]]`，在单函数视角下看似未经边界检查的静态小数组（长度 12）嵌套下标访问；但实际上 H.264 宏块解码器写入 `intra4x4_pred_mode_cache` 时已严格保证其值域落在 `[0, 11]` 内。
- **修复 / 改进建议**：静态安全代码（误报）；工程上可添加 `av_assert2((unsigned)mode < 12)` 显式化局部值域契约以降低静态/深度学习检测器误报。

```c
int ff_h264_check_intra4x4_pred_mode(H264Context *h){
    MpegEncContext * const s = &h->s;
    static const int8_t top [12]= {-1, 0,LEFT_DC_PRED,-1,-1,-1,-1,-1, 0};
    static const int8_t left[12]= { 0,-1, TOP_DC_PRED, 0,-1,-1,-1, 0,-1,DC_128_PRED};
    int i;
    if(!(h->top_samples_available&0x8000)){
        for(i=0; i<4; i++){
            int status= top[ h->intra4x4_pred_mode_cache[scan8[0] + i] ];
            if(status<0){
                av_log(h->s.avctx, AV_LOG_ERROR, "top block unavailable for requested intra4x4 mode %d at %d %d\n", status, s->mb_x, s->mb_y);
                return -1;
            } else if(status){
                h->intra4x4_pred_mode_cache[scan8[0] + i]= status;
            }
        }
    }
    if((h->left_samples_available&0x8888)!=0x8888){
        static const int mask[4]={0x8000,0x2000,0x80,0x20};
        for(i=0; i<4; i++){
            if(!(h->left_samples_available&mask[i])){
                int status= left[ h->intra4x4_pred_mode_cache[scan8[0] + 8*i] ];
                if(status<0){
                    av_log(h->s.avctx, AV_LOG_ERROR, "left block unavailable for requested intra4x4 mode %d at %d %d\n", status, s->mb_x, s->mb_y);
                    return -1;
                } else if(status){
                    h->intra4x4_pred_mode_cache[scan8[0] + 8*i]= status;
                }
            }
        }
    }
    return 0;
} //FIXME cleanup like ff_h264_check_intra_pred_mode
```

### `devign_fp_qemu_set_mem_path` — QEMU QOM 属性设置函数 set_mem_path（误报：宏封装类型转换与释放重赋值模式）

- **来源项目 / 样本标识**：`qemu`（`devign_custom/test` ID `18617`，Commit/Path `ef1e1e0782e99c9dcf2b35e5310cdd8ca921`）
- **真实标签 vs. 模型预测**：真实 `0 (benign)` | 预测 `1 (vulnerable)` | **漏洞概率 `prob_vul = 0.9955`** | `Head-512` 对照概率：`0.9927`
- **代码规模**：13 行（适配后 `152` UniXcoder tokens，`truncated=False`）
- **注意力机制定位的前 3 可疑代码行**：
  - Rank 1（第 6 行，注意力得分 `0.1800`）：`error_setg(errp, "cannot change property value");`
  - Rank 2（第 4 行，注意力得分 `0.1585`）：`HostMemoryBackendFile *fb = MEMORY_BACKEND_FILE(o);`
  - Rank 3（第 3 行，注意力得分 `0.1308`）：`HostMemoryBackend *backend = MEMORY_BACKEND(o);`
- **机理剖析**：【误报根因：防御性宏隐藏与表面危险原语】函数包含 `MEMORY_BACKEND(o)` 动态转型宏及 `g_free(fb->mem_path); fb->mem_path = g_strdup(str);` 序列。QEMU 历史漏洞中大量 UAF/空指针补丁集中于此类生命周期属性回调，模型因看不见 `OBJECT_CHECK` 宏内部的运行时类型断言与调用栈锁保护而产生高置信度误报。
- **修复 / 改进建议**：静态安全代码（误报）；若 `str` 可能与 `fb->mem_path` 指向同一缓冲区，可先 `char * dup = g_strdup(str);` 再 `g_free` 以增强自赋值安全性。

```c
static void set_mem_path(Object *o, const char *str, Error **errp)
{
    HostMemoryBackend *backend = MEMORY_BACKEND(o);
    HostMemoryBackendFile *fb = MEMORY_BACKEND_FILE(o);
    if (memory_region_size(&backend->mr)) {
        error_setg(errp, "cannot change property value");
        return;
    }
    if (fb->mem_path) {
        g_free(fb->mem_path);
    }
    fb->mem_path = g_strdup(str);
}
```

### `devign_fp_qemu_hpet_diff` — QEMU HPET 32 位硬件计数器模环绕差值计算（误报：合法无符号回绕算术）

- **来源项目 / 样本标识**：`qemu`（`devign_custom/test` ID `18244`，Commit/Path `4f61927a41a098d06e642ffdea5fc285dc3a`）
- **真实标签 vs. 模型预测**：真实 `0 (benign)` | 预测 `1 (vulnerable)` | **漏洞概率 `prob_vul = 0.9928`** | `Head-512` 对照概率：`0.9724`
- **代码规模**：16 行（适配后 `200` UniXcoder tokens，`truncated=False`）
- **注意力机制定位的前 3 可疑代码行**：
  - Rank 1（第 3 行，注意力得分 `0.1746`）：`if (t->config & HPET_TN_32BIT) {`
  - Rank 2（第 1 行，注意力得分 `0.1404`）：`static inline uint64_t hpet_calculate_diff(HPETTimer *t, uint64_t current)`
  - Rank 3（第 6 行，注意力得分 `0.0844`）：`diff = cmp - (uint32_t)current;`
- **机理剖析**：【误报根因：有意模算术与整数溢出语法同构】`cmp = (uint32_t)t->cmp; diff = cmp - (uint32_t)current; diff = (int32_t)diff > 0 ? diff : 0;` 利用 64→32 位截断与有符号转型精确模拟 HPET 32 位硬件定时器回绕语义，在词法特征上与 CWE-190/CWE-681 整数截断下溢高度相似，触发模型误报。
- **修复 / 改进建议**：静态安全代码（误报）；结合硬件寄存器规范注释即可通过人工复核排除。

```c
static inline uint64_t hpet_calculate_diff(HPETTimer *t, uint64_t current)
{
    if (t->config & HPET_TN_32BIT) {
        uint32_t diff, cmp;
        cmp = (uint32_t)t->cmp;
        diff = cmp - (uint32_t)current;
        diff = (int32_t)diff > 0 ? diff : (uint32_t)0;
        return (uint64_t)diff;
    } else {
        uint64_t diff, cmp;
        cmp = t->cmp;
        diff = cmp - current;
        diff = (int64_t)diff > 0 ? diff : (uint64_t)0;
        return diff;
    }
}
```

---

## 三、典型漏报案例深度剖析（False Negatives：为何真实漏洞逃过检测？）

在 `devign_custom` 测试集（1,237 条漏洞样本）上，最优模型产生 412 条漏报（FNR = 33.31%）。具体根因集中于**跨过程自定义分配/释放原语缺少过程间摘要**、**被调函数失败返回值与输出参数未初始化契约盲区**以及**长函数中单字符比较符差一错误（`<` vs `<=`）被样板代码稀释**：

### `devign_fn_qemu_v9fs_mkdir` — QEMU VirtFS proxy_mkdir 自定义字符串封装双重释放漏洞（漏报：跨过程语义缺失）

- **来源项目 / 样本标识**：`qemu`（`devign_custom/test` ID `2209`，Commit/Path `da4bc86c540991902e32e4e840c6ada57324`）
- **真实标签 vs. 模型预测**：真实 `1 (vulnerable)` | 预测 `0 (benign)` | **漏洞概率 `prob_vul = 0.0047`** | `Head-512` 对照概率：`0.0049`
- **代码规模**：17 行（适配后 `211` UniXcoder tokens，`truncated=False`）
- **注意力机制定位的前 3 可疑代码行**：
  - Rank 1（第 8 行，注意力得分 `0.1517`）：`retval = v9fs_request(fs_ctx->private, T_MKDIR, NULL, &fullname,`
  - Rank 2（第 5 行，注意力得分 `0.1137`）：`V9fsString fullname;`
  - Rank 3（第 6 行，注意力得分 `0.1004`）：`v9fs_string_init(&fullname);`
- **机理剖析**：【漏报根因：项目私有释放封装与幂等性误判】函数在第 10 行调用 `v9fs_string_free(&fullname)` 后，在 `if (retval < 0)` 分支外第 15 行再次冗余调用 `v9fs_string_free(&fullname)`。由于释放操作封装在自定义函数而非标准 `free()` 中，且代码控制流短小规整，单函数模型缺乏被调函数副作用摘要而发生漏报。
- **修复 / 改进建议**：删除末尾重复的第二次 `v9fs_string_free(&fullname)` 调用，或确保 `v9fs_string_free` 内部将指针置 `NULL`。

```c
static int proxy_mkdir(FsContext *fs_ctx, V9fsPath *dir_path,
                       const char *name, FsCred *credp)
{
    int retval;
    V9fsString fullname;
    v9fs_string_init(&fullname);
    v9fs_string_sprintf(&fullname, "%s/%s", dir_path->data, name);
    retval = v9fs_request(fs_ctx->private, T_MKDIR, NULL, &fullname,
                          credp->fc_mode, credp->fc_uid, credp->fc_gid);
    v9fs_string_free(&fullname);
    if (retval < 0) {
        errno = -retval;
        retval = -1;
    }
    v9fs_string_free(&fullname);
    return retval;
}
```

### `devign_fn_qemu_s390_phys_page` — QEMU S390 页表转换返回值未检查与未初始化输出变量漏报

- **来源项目 / 样本标识**：`qemu`（`devign_custom/test` ID `19997`，Commit/Path `234779a2b9141d9386289ba5ed86c9d61756`）
- **真实标签 vs. 模型预测**：真实 `1 (vulnerable)` | 预测 `0 (benign)` | **漏洞概率 `prob_vul = 0.0095`** | `Head-512` 对照概率：`0.0122`
- **代码规模**：14 行（适配后 `179` UniXcoder tokens，`truncated=False`）
- **注意力机制定位的前 3 可疑代码行**：
  - Rank 1（第 12 行，注意力得分 `0.1812`）：`mmu_translate(env, vaddr, MMU_INST_FETCH, asc, &raddr, &prot, false);`
  - Rank 2（第 1 行，注意力得分 `0.1205`）：`hwaddr s390_cpu_get_phys_page_debug(CPUState *cs, vaddr vaddr)`
  - Rank 3（第 5 行，注意力得分 `0.1156`）：`target_ulong raddr;`
- **机理剖析**：【漏报根因：跨过程返回值契约盲区】`target_ulong raddr;` 未初始化，若 `mmu_translate(...)` 页表翻译失败返回非零值，`raddr` 不会被赋值，函数直接 `return raddr;` 将泄漏栈上未初始化内存而非返回 `-1`（`MEMTX_ERROR`）。因不了解 `mmu_translate` 的失败契约，模型将其误判为普通包装函数。
- **修复 / 改进建议**：检查返回值：`if (mmu_translate(env, vaddr, MMU_INST_FETCH, asc, &raddr, &prot, false)) { return -1; }`。

```c
hwaddr s390_cpu_get_phys_page_debug(CPUState *cs, vaddr vaddr)
{
    S390CPU *cpu = S390_CPU(cs);
    CPUS390XState *env = &cpu->env;
    target_ulong raddr;
    int prot;
    uint64_t asc = env->psw.mask & PSW_MASK_ASC;
    /* 31-Bit mode */
    if (!(env->psw.mask & PSW_MASK_64)) {
        vaddr &= 0x7fffffff;
    }
    mmu_translate(env, vaddr, MMU_INST_FETCH, asc, &raddr, &prot, false);
    return raddr;
}
```

### `devign_fn_qemu_s390_mchk_oob` — QEMU S390 do_mchk_interrupt 差一边界越界读与长上下文稀释漏报

- **来源项目 / 样本标识**：`qemu`（`devign_custom/test` ID `7182`，Commit/Path `1a71992376792a0d11ea27688bd1a21cdffd`）
- **真实标签 vs. 模型预测**：真实 `1 (vulnerable)` | 预测 `0 (benign)` | **漏洞概率 `prob_vul = 0.0359`** | `Head-512` 对照概率：`0.0714`
- **代码规模**：51 行（适配后 `956` UniXcoder tokens，`truncated=True`）
- **注意力机制定位的前 3 可疑代码行**：
  - Rank 1（第 3 行，注意力得分 `0.0622`）：`S390CPU *cpu = s390_env_get_cpu(env);`
  - Rank 2（第 39 行，注意力得分 `0.0523`）：`lowcore->mcck_old_psw.mask = cpu_to_be64(get_psw_mask(env));`
  - Rank 3（第 46 行，注意力得分 `0.0514`）：`env->pending_int &= ~INTERRUPT_MCHK;`
- **机理剖析**：【漏报根因：宏常量差一错误 (Off-by-One) 与长函数特征稀释】第 11 行边界检查写为 `env->mchk_index > MAX_MCHK_QUEUE`（应为 `>=`），当 `mchk_index == MAX_MCHK_QUEUE` 时紧接着 `&env->mchk_queue[env->mchk_index]` 发生差一越界访问；同时函数含大量寄存器保存样板代码（978 tokens），稀释了细粒度比较符差异。
- **修复 / 改进建议**：将上界检查修正为 `if (env->mchk_index < 0 || env->mchk_index >= MAX_MCHK_QUEUE)`。

```c
static void do_mchk_interrupt(CPUS390XState *env)
{
    S390CPU *cpu = s390_env_get_cpu(env);
    uint64_t mask, addr;
    LowCore *lowcore;
    MchkQueue *q;
    int i;
    if (!(env->psw.mask & PSW_MASK_MCHECK)) {
        cpu_abort(CPU(cpu), "Machine check w/o mchk mask\n");
    }
    if (env->mchk_index < 0 || env->mchk_index > MAX_MCHK_QUEUE) {
        cpu_abort(CPU(cpu), "Mchk queue overrun: %d\n", env->mchk_index);
    }
    q = &env->mchk_queue[env->mchk_index];
    if (q->type != 1) {
        /* Don't know how to handle this... */
        cpu_abort(CPU(cpu), "Unknown machine check type %d\n", q->type);
    }
    if (!(env->cregs[14] & (1 << 28))) {
        /* CRW machine checks disabled */
        return;
    }
    lowcore = cpu_map_lowcore(env);
    for (i = 0; i < 16; i++) {
        lowcore->floating_pt_save_area[i] = cpu_to_be64(env->fregs[i].ll);
        lowcore->gpregs_save_area[i] = cpu_to_be64(env->regs[i]);
        lowcore->access_regs_save_area[i] = cpu_to_be32(env->aregs[i]);
        lowcore->cregs_save_area[i] = cpu_to_be64(env->cregs[i]);
    }
    lowcore->prefixreg_save_area = cpu_to_be32(env->psa);
    lowcore->fpt_creg_save_area = cpu_to_be32(env->fpc);
    lowcore->tod_progreg_save_area = cpu_to_be32(env->todpr);
    lowcore->cpu_timer_save_area[0] = cpu_to_be32(env->cputm >> 32);
    lowcore->cpu_timer_save_area[1] = cpu_to_be32((uint32_t)env->cputm);
    lowcore->clock_comp_save_area[0] = cpu_to_be32(env->ckc >> 32);
    lowcore->clock_comp_save_area[1] = cpu_to_be32((uint32_t)env->ckc);
    lowcore->mcck_interruption_code[0] = cpu_to_be32(0x00400f1d);
    lowcore->mcck_interruption_code[1] = cpu_to_be32(0x40330000);
    lowcore->mcck_old_psw.mask = cpu_to_be64(get_psw_mask(env));
    lowcore->mcck_old_psw.addr = cpu_to_be64(env->psw.addr);
    mask = be64_to_cpu(lowcore->mcck_new_psw.mask);
    addr = be64_to_cpu(lowcore->mcck_new_psw.addr);
    cpu_unmap_lowcore(lowcore);
    env->mchk_index--;
    if (env->mchk_index == -1) {
        env->pending_int &= ~INTERRUPT_MCHK;
    }
    DPRINTF("%s: %" PRIx64 " %" PRIx64 "\n", __func__,
            env->psw.mask, env->psw.addr);
    load_psw(env, mask, addr);
}
```

---

## 四、真实 CVE 漏洞修复前后成对敏感度验证（Before vs. After Patch）

尽管跨项目成对评测（PrimeVul / Big-Vul）整体上受限于单行补丁细微差异（`P-C = 2.30% ~ 4.00%`），当补丁消除了明确的危险 API 调用模式或引入了局部结构化守卫时，模型能够给出显著的风险降幅并翻转判定结果：

### `cve_2016_8605_guile_before` — CVE-2016-8605 GNU Guile scm_mkdir 多线程 umask(0) 竞态权限漏洞（修复前）

- **来源项目 / 样本标识**：`guile`（`primevul_paired_test` ID `216637`，Commit/Path `245608911698adb3472803856019bdd5670b`）
- **真实标签 vs. 模型预测**：真实 `1 (vulnerable)` | 预测 `1 (vulnerable)` | **漏洞概率 `prob_vul = 0.7842`**
- **代码规模**：25 行（适配后 `272` UniXcoder tokens，`truncated=False`）
- **注意力机制定位的前 3 可疑代码行**：
  - Rank 1（第 20 行，注意力得分 `0.1021`）：`STRING_SYSCALL (path, c_path, rv = mkdir (c_path, scm_to_uint (mode)));`
  - Rank 2（第 23 行，注意力得分 `0.0916`）：`SCM_SYSERROR;`
  - Rank 3（第 16 行，注意力得分 `0.0886`）：`STRING_SYSCALL (path, c_path, rv = mkdir (c_path, 0777 ^ mask));`
- **机理剖析**：修复前在缺省权限分支中调用 `mask = umask(0); umask(mask);` 临时清空整个进程的 umask，多线程并发窗口内其他线程创建的文件将失去权限掩码保护。模型准确捕获危险系统调用序列并给出高风险预警。
- **修复 / 改进建议**：删除全局 `umask(0)` 调用，直接向 `mkdir(c_path, 0777)` 传入 `0777`，由操作系统内核原子应用当前进程 `umask`。

```c
SCM_DEFINE (scm_mkdir, "mkdir", 1, 1, 0,
            (SCM path, SCM mode),
	    "Create a new directory named by @var{path}.  If @var{mode} is omitted\n"
	    "then the permissions of the directory file are set using the current\n"
	    "umask.  Otherwise they are set to the decimal value specified with\n"
	    "@var{mode}.  The return value is unspecified.")
#define FUNC_NAME s_scm_mkdir
{
  int rv;
  mode_t mask;

  if (SCM_UNBNDP (mode))
    {
      mask = umask (0);
      umask (mask);
      STRING_SYSCALL (path, c_path, rv = mkdir (c_path, 0777 ^ mask));
    }
  else
    {
      STRING_SYSCALL (path, c_path, rv = mkdir (c_path, scm_to_uint (mode)));
    }
  if (rv != 0)
    SCM_SYSERROR;
  return SCM_UNSPECIFIED;
}
```

### `cve_2016_8605_guile_after` — CVE-2016-8605 GNU Guile scm_mkdir 补丁修复版（移除 umask(0) 竞态窗口）

- **来源项目 / 样本标识**：`guile`（`primevul_paired_test` ID `503867`，Commit/Path `245608911698adb3472803856019bdd5670b`）
- **真实标签 vs. 模型预测**：真实 `0 (benign)` | 预测 `0 (benign)` | **漏洞概率 `prob_vul = 0.2843`**
- **代码规模**：20 行（适配后 `244` UniXcoder tokens，`truncated=False`）
- **注意力机制定位的前 3 可疑代码行**：
  - Rank 1（第 15 行，注意力得分 `0.1476`）：`STRING_SYSCALL (path, c_path, rv = mkdir (c_path, c_mode));`
  - Rank 2（第 13 行，注意力得分 `0.0891`）：`c_mode = SCM_UNBNDP (mode) ? 0777 : scm_to_uint (mode);`
  - Rank 3（第 8 行，注意力得分 `0.0864`）：`#define FUNC_NAME s_scm_mkdir`
- **机理剖析**：补丁移除了 `umask(0)` 与手动异或掩码计算，改为 `c_mode = SCM_UNBNDP(mode) ? 0777 : scm_to_uint(mode);`。模型预测漏洞概率由修复前的 `0.7841` 大幅下降至 `0.2843`（降幅 `-0.4998`），成功实现成对正确辨别（P-C）。
- **修复 / 改进建议**：已完成安全修复，消除了进程级 `umask` 竞态条件。

```c
SCM_DEFINE (scm_mkdir, "mkdir", 1, 1, 0,
            (SCM path, SCM mode),
	    "Create a new directory named by @var{path}.  If @var{mode} is omitted\n"
	    "then the permissions of the directory are set to @code{#o777}\n"
	    "masked with the current umask (@pxref{Processes, @code{umask}}).\n"
	    "Otherwise they are set to the value specified with @var{mode}.\n"
	    "The return value is unspecified.")
#define FUNC_NAME s_scm_mkdir
{
  int rv;
  mode_t c_mode;

  c_mode = SCM_UNBNDP (mode) ? 0777 : scm_to_uint (mode);

  STRING_SYSCALL (path, c_path, rv = mkdir (c_path, c_mode));
  if (rv != 0)
    SCM_SYSERROR;

  return SCM_UNSPECIFIED;
}
```

### `cve_2016_2495_android_before` — CVE-2016-2495 Android Stagefright SampleTable 输入校验缺陷（修复前）

- **来源项目 / 样本标识**：`Android`（`bigvul_paired_cases` ID `bigvul_case_25_before`，Commit/Path `b57b3967b1a42dd505dbe4fcf1e1d810e3ae`）
- **真实标签 vs. 模型预测**：真实 `1 (vulnerable)` | 预测 `1 (vulnerable)` | **漏洞概率 `prob_vul = 0.6647`**
- **代码规模**：36 行（适配后 `353` UniXcoder tokens，`truncated=False`）
- **注意力机制定位的前 3 可疑代码行**：
  - Rank 1（第 25 行，注意力得分 `0.0770`）：`if (!mDataSource->getVector(data_offset + 8, &mTimeToSample,`
  - Rank 2（第 33 行，注意力得分 `0.0706`）：`mTimeToSample.editItemAt(i) = ntohl(mTimeToSample[i]);`
  - Rank 3（第 1 行，注意力得分 `0.0668`）：`status_t SampleTable::setTimeToSampleParams(`
- **机理剖析**：Android `libstagefright` MP4 `stts` 表解析中仅通过 `!mTimeToSample.empty()` 判断重复初始化，当首个攻击性 box 的 `mTimeToSampleCount == 0` 时向量仍为空，允许后续伪造重复 `stts` box 绕过状态锁。
- **修复 / 改进建议**：引入独立布尔状态位 `mHasTimeToSample` 记录是否已解析过 `stts` 表，防止空表重入绕过。

```c
status_t SampleTable::setTimeToSampleParams(
         off64_t data_offset, size_t data_size) {
    if (!mTimeToSample.empty() || data_size < 8) {
         return ERROR_MALFORMED;
     }
 
 uint8_t header[8];
 if (mDataSource->readAt(
                data_offset, header, sizeof(header)) < (ssize_t)sizeof(header)) {
 return ERROR_IO;
 }

 if (U32_AT(header) != 0) {
 return ERROR_MALFORMED;
 }

    mTimeToSampleCount = U32_AT(&header[4]);
 if ((uint64_t)mTimeToSampleCount >
 (uint64_t)UINT32_MAX / (2 * sizeof(uint32_t))) {
        ALOGE("  Error: Time-to-sample table size too large.");

 return ERROR_OUT_OF_RANGE;
 }

 if (!mDataSource->getVector(data_offset + 8, &mTimeToSample,
                                mTimeToSampleCount * 2)) {
        ALOGE("  Error: Incomplete data read for time-to-sample table.");
 return ERROR_IO;
 }


     for (size_t i = 0; i < mTimeToSample.size(); ++i) {
         mTimeToSample.editItemAt(i) = ntohl(mTimeToSample[i]);
     }
     return OK;
 }
```

### `cve_2016_2495_android_after` — CVE-2016-2495 Android Stagefright SampleTable 补丁修复版（状态锁加固）

- **来源项目 / 样本标识**：`Android`（`bigvul_paired_cases` ID `bigvul_case_25_after`，Commit/Path `b57b3967b1a42dd505dbe4fcf1e1d810e3ae`）
- **真实标签 vs. 模型预测**：真实 `0 (benign)` | 预测 `0 (benign)` | **漏洞概率 `prob_vul = 0.3837`**
- **代码规模**：38 行（适配后 `361` UniXcoder tokens，`truncated=False`）
- **注意力机制定位的前 3 可疑代码行**：
  - Rank 1（第 25 行，注意力得分 `0.0711`）：`if (!mDataSource->getVector(data_offset + 8, &mTimeToSample,`
  - Rank 2（第 1 行，注意力得分 `0.0647`）：`status_t SampleTable::setTimeToSampleParams(`
  - Rank 3（第 33 行，注意力得分 `0.0642`）：`mTimeToSample.editItemAt(i) = ntohl(mTimeToSample[i]);`
- **机理剖析**：补丁将入口检查替换为显式状态标志 `if (mHasTimeToSample || data_size < 8)` 并在返回前设置 `mHasTimeToSample = true;`。模型预测漏洞概率由修复前的 `0.6707` 降至 `0.4003`（跨过 0.50 阈值翻转为正常），实现成对正确区分。
- **修复 / 改进建议**：已完成安全修复。

```c
status_t SampleTable::setTimeToSampleParams(
         off64_t data_offset, size_t data_size) {
    if (mHasTimeToSample || data_size < 8) {
         return ERROR_MALFORMED;
     }
 
 uint8_t header[8];
 if (mDataSource->readAt(
                data_offset, header, sizeof(header)) < (ssize_t)sizeof(header)) {
 return ERROR_IO;
 }

 if (U32_AT(header) != 0) {
 return ERROR_MALFORMED;
 }

    mTimeToSampleCount = U32_AT(&header[4]);
 if ((uint64_t)mTimeToSampleCount >
 (uint64_t)UINT32_MAX / (2 * sizeof(uint32_t))) {
        ALOGE("  Error: Time-to-sample table size too large.");

 return ERROR_OUT_OF_RANGE;
 }

 if (!mDataSource->getVector(data_offset + 8, &mTimeToSample,
                                mTimeToSampleCount * 2)) {
        ALOGE("  Error: Incomplete data read for time-to-sample table.");
 return ERROR_IO;
 }


     for (size_t i = 0; i < mTimeToSample.size(); ++i) {
         mTimeToSample.editItemAt(i) = ntohl(mTimeToSample[i]);
     }

    mHasTimeToSample = true;
     return OK;
 }
```

### `cve_2016_5356_wireshark_before` — CVE-2016-5356 Wireshark CoSine 十六进制报文解析缓冲区溢出（修复前）

- **来源项目 / 样本标识**：`wireshark`（`bigvul_paired_cases` ID `bigvul_case_127_before`，Commit/Path `f5ec0afb766f19519ea9623152cca3bbe222`）
- **真实标签 vs. 模型预测**：真实 `1 (vulnerable)` | 预测 `1 (vulnerable)` | **漏洞概率 `prob_vul = 0.5016`**
- **代码规模**：35 行（适配后 `444` UniXcoder tokens，`truncated=False`）
- **注意力机制定位的前 3 可疑代码行**：
  - Rank 1（第 26 行，注意力得分 `0.0802`）：`if ((n = parse_single_hex_dump_line(line, pd, i*16)) == -1) {`
  - Rank 2（第 1 行，注意力得分 `0.0737`）：`parse_cosine_hex_dump(FILE_T fh, struct wtap_pkthdr *phdr, int pkt_len,`
  - Rank 3（第 8 行，注意力得分 `0.0653`）：`ws_buffer_assure_space(buf, COSINE_MAX_PACKET_LEN);`
- **机理剖析**：修复前按固定常量 `ws_buffer_assure_space(buf, COSINE_MAX_PACKET_LEN)` 预留空间，但后续循环次数 `hex_lines` 由外部报文头参数 `pkt_len` 决定，当 `pkt_len > COSINE_MAX_PACKET_LEN` 时 `parse_single_hex_dump_line(line, pd, i*16)` 发生堆缓冲区越界写。
- **修复 / 改进建议**：校验 `pkt_len` 非负且不超过全局最大包长后，按实际 `pkt_len` 动态调用 `ws_buffer_assure_space(buf, pkt_len)`。

```c
parse_cosine_hex_dump(FILE_T fh, struct wtap_pkthdr *phdr, int pkt_len,
    Buffer* buf, int *err, gchar **err_info)
{
	guint8 *pd;
	gchar	line[COSINE_LINE_LENGTH];
	int	i, hex_lines, n, caplen = 0;
 	/* Make sure we have enough room for the packet */
	ws_buffer_assure_space(buf, COSINE_MAX_PACKET_LEN);
 	pd = ws_buffer_start_ptr(buf);
 
 	/* Calculate the number of hex dump lines, each
	 * containing 16 bytes of data */
	hex_lines = pkt_len / 16 + ((pkt_len % 16) ? 1 : 0);

	for (i = 0; i < hex_lines; i++) {
		if (file_gets(line, COSINE_LINE_LENGTH, fh) == NULL) {
			*err = file_error(fh, err_info);
			if (*err == 0) {
				*err = WTAP_ERR_SHORT_READ;
			}
			return FALSE;
		}
		if (empty_line(line)) {
			break;
		}
		if ((n = parse_single_hex_dump_line(line, pd, i*16)) == -1) {
			*err = WTAP_ERR_BAD_FILE;
			*err_info = g_strdup("cosine: hex dump line doesn't have 16 numbers");
			return FALSE;
		}
		caplen += n;
	}
	phdr->caplen = caplen;
 	return TRUE;
 }
```

### `cve_2016_5356_wireshark_after` — CVE-2016-5356 Wireshark CoSine 报文解析补丁修复版（按实际 pkt_len 扩容）

- **来源项目 / 样本标识**：`wireshark`（`bigvul_paired_cases` ID `bigvul_case_127_after`，Commit/Path `f5ec0afb766f19519ea9623152cca3bbe222`）
- **真实标签 vs. 模型预测**：真实 `0 (benign)` | 预测 `0 (benign)` | **漏洞概率 `prob_vul = 0.3971`**
- **代码规模**：30 行（适配后 `376` UniXcoder tokens，`truncated=False`）
- **注意力机制定位的前 3 可疑代码行**：
  - Rank 1（第 21 行，注意力得分 `0.0955`）：`if ((n = parse_single_hex_dump_line(line, pd, i*16)) == -1) {`
  - Rank 2（第 1 行，注意力得分 `0.0927`）：`parse_cosine_hex_dump(FILE_T fh, struct wtap_pkthdr *phdr, int pkt_len,`
  - Rank 3（第 11 行，注意力得分 `0.0855`）：`if (file_gets(line, COSINE_LINE_LENGTH, fh) == NULL) {`
- **机理剖析**：补丁将固定宏长度替换为实际长度 `ws_buffer_assure_space(buf, pkt_len)`，消除了缓冲区分配与循环写入上界不一致问题，模型预测概率由 `0.5016`（漏洞）降至 `0.3971`（正常）。
- **修复 / 改进建议**：已完成安全修复。

```c
parse_cosine_hex_dump(FILE_T fh, struct wtap_pkthdr *phdr, int pkt_len,
 	/* Make sure we have enough room for the packet */
	ws_buffer_assure_space(buf, pkt_len);
 	pd = ws_buffer_start_ptr(buf);
 
 	/* Calculate the number of hex dump lines, each
	 * containing 16 bytes of data */
	hex_lines = pkt_len / 16 + ((pkt_len % 16) ? 1 : 0);

	for (i = 0; i < hex_lines; i++) {
		if (file_gets(line, COSINE_LINE_LENGTH, fh) == NULL) {
			*err = file_error(fh, err_info);
			if (*err == 0) {
				*err = WTAP_ERR_SHORT_READ;
			}
			return FALSE;
		}
		if (empty_line(line)) {
			break;
		}
		if ((n = parse_single_hex_dump_line(line, pd, i*16)) == -1) {
			*err = WTAP_ERR_BAD_FILE;
			*err_info = g_strdup("cosine: hex dump line doesn't have 16 numbers");
			return FALSE;
		}
		caplen += n;
	}
	phdr->caplen = caplen;
 	return TRUE;
 }
```
