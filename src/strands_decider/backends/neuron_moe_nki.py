"""Routed experts for the Neuron backend: a rank's local experts on only the tokens routed to them.

`routed_experts(x, comb, e_gu, e_down)` returns what the dense-masked path computes,
sum over the local experts e of comb[:, e] * expert_e(x), but each expert runs only on the tokens
whose top k include it. The token lists come from the NKI Library's find_nonzero_indices; the
experts run in an NKI kernel (`_build_kernel`):

For each local expert in turn, both physical cores of the LNC=2 NeuronCore load their half of the
expert's intermediate dimension (gate/up columns and down-projection rows) into SBUF once, then
run a dynamic loop over the expert's 128-token chunks: gather the chunk's rows of x (indirect
DMA), transpose them on the PE, gate/up projection, GELU(tanh)(gate) * up, transpose, down
projection over the core's half, scale each row by its routing weight, and add the rows into the
core's own bf16 partial sums in HBM (DMA read-modify-write). After a barrier the two cores add
the partials into the bf16 result, each for every other 128-row tile. Both cores run the same
trip counts (with the cores on different experts, dynamic loops of 8 or more iterations hung
the core). Each expert's first chunk runs outside the dynamic loop. The scheduler does not
overlap one trip of a dynamic loop with the next, so the kernel pipelines by hand: each chunk
gathers the next chunk's inputs while it computes and adds the previous chunk's rows, and the
next expert's gate/up weights load into a second SBUF slot during the current expert. At LNC=1
(`lnc()`) the one core takes the whole intermediate dimension and its sums are the result.

Imports of torch-neuronx, nki and nkilib happen on first use, so this module imports anywhere.
"""

from __future__ import annotations

from typing import Any

P = 128
PSUM_F = 512
ROWS_MAX = 16384  # longest prompt find_nonzero_indices takes as one chunk (routed_experts)
FNZ_CHUNK = 4096  # its chunk past that, at LNC=2
_CACHE: dict[str, Any] = {}

# NKI 0.8 (Neuron SDK 2.34) moved the LNC barrier to nki.lnc and deprecated nki.isa's. Resolved here,
# outside the traced code: torch.compile can't trace an import that fails (NKI 0.7 has no nki.lnc).
try:
    from nki.lnc import core_barrier as _lnc_core_barrier
except ImportError:
    _lnc_core_barrier = None


def lnc() -> int:
    """Physical cores per logical NeuronCore: NEURON_LOGICAL_NC_CONFIG, which torch-neuronx sets
    on import when unset (2 on trn2). Call it only after torch-neuronx has been imported (the ranks
    do, in neuron_model): before that, an unset variable reads as this function's own default of
    2, not as the runtime's choice."""
    import os

    return int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))


def lean_glue() -> bool:
    """STRANDS_NEURON_MOE_ROUTED_LEAN (on unless 0): routed_experts passes find_nonzero_indices'
    outputs to the kernel as they are (_build_kernel's lean_glue) instead of building padded
    tables."""
    import os

    return os.environ.get("STRANDS_NEURON_MOE_ROUTED_LEAN", "1") != "0"


def _build_kernel(
    ncores: int = 2,
    prefetch: bool = True,
    defer_scatter: bool = True,
    prefetch_weights: bool = True,
    hwdge_weights: bool = True,
    lean_glue: bool = False,
) -> Any:
    """The routed-experts kernel for `ncores` physical cores per logical core. The flags (all on
    by default) switch each pipelining step off on its own, for A/B runs and the simulator:
    `prefetch` gathers the next chunk's token ids, rows of x and routing weights while the
    current chunk computes; `defer_scatter` adds a chunk's rows into the partial sums at the
    start of the next chunk instead of at its end; `prefetch_weights` loads the next expert's
    gate/up weights into a second SBUF slot during the current expert; `hwdge_weights` puts the
    weight loads on the hardware DMA queues, apart from the gathers' and scatter-adds'.
    `lean_glue` takes find_nonzero_indices' outputs as they are (`routed_experts` builds no tables):
    idx [EL, T] with -1 in the unused slots, nch [1, EL] the token counts, aff [T*EL, 1] with no
    padding rows; the kernel clamps the gathers, weighs the -1 slots 0 and adds them to row T + slot,
    and loads the first experts' weights before it zeroes the partial sums."""
    import nki
    import nki.isa as nisa
    import nki.language as nl

    core_barrier = _lnc_core_barrier or nisa.core_barrier
    bf16, i32, f32, sbuf = nl.bfloat16, nl.int32, nl.float32, nl.sbuf

    @nki.jit  # type: ignore[untyped-decorator]
    def routed_kernel(x: Any, idx: Any, nch: Any, aff: Any, wgu: Any, wd: Any) -> Any:
        """x [T, D] bf16; idx [EL, T/P + 1, P] int32: each expert's token ids, then T + slot in
        the unused slots of its last chunk and in one more chunk of padding (they gather row
        T - 1, weigh 0, and add to partial row T + slot, unique in the chunk); nch [1, EL] int32:
        chunks per expert; aff [(T+P)*EL, 1] float32: token t's weight for expert e at t*EL + e
        (0 for t >= T); wgu [D, EL', 2I] (gate | up), wd [EL', I, D] (EL' >= EL): the model's layout,
        of which the first EL slots run. Returns
        [T, D] bf16."""
        # the first EL (idx's) of wgu's slots: a rank may hold more than a pass runs
        _, EL_W, I2 = wgu.shape
        EL = idx.shape[0]
        inter = I2 // 2
        H = inter // ncores
        if lean_glue:  # idx [EL, T]: no padding chunk
            NCH = idx.shape[1] // P
            NCHX = NCH
        else:  # chunk slots per expert: T/P, then the padding chunk a prefetch may read
            NCHX = idx.shape[1]
            NCH = NCHX - 1
        T = NCH * P
        TP, D = T + P, x.shape[1]
        KD = D // P
        KH = (H + P - 1) // P
        core = nl.program_id(axis=0) if ncores > 1 else 0
        out = nl.ndarray((ncores * TP, D), dtype=bf16, buffer=nl.shared_hbm)
        base = core * TP
        ident = nl.shared_identity_matrix(P, dtype=bf16)
        idx2 = idx.reshape((EL * NCHX, P))
        row = EL_W * I2  # rows of wgu are EL_W * 2I apart
        dge = {"dge_mode": nisa.dge_mode.hwdge} if hwdge_weights else {}

        # SBUF, allocated once: a function with a dynamic loop gets no automatic address rotation,
        # so every second buffer below is explicit. Weights: one or two gate/up slots, one down.
        wgs = [
            nl.ndarray((P, KD, 2 * H), dtype=bf16, buffer=sbuf)
            for _ in range(2 if prefetch_weights else 1)
        ]
        wdn = nl.ndarray((P, KH, D), dtype=bf16, buffer=sbuf)
        # A chunk's inputs: set 1 holds the dynamic loop's next chunk; sets 0 and 2 the even and
        # odd experts' first chunks.
        xs = [nl.ndarray((P, D), dtype=bf16, buffer=sbuf) for _ in range(3)]
        tok = [nl.ndarray((P, 1), dtype=i32, buffer=sbuf) for _ in range(3)]
        af = [nl.ndarray((P, 1), dtype=f32, buffer=sbuf) for _ in range(3)]
        tok_x = [nl.ndarray((P, 1), dtype=i32, buffer=sbuf) for _ in range(3)]
        addr = [nl.ndarray((P, 1), dtype=i32, buffer=sbuf) for _ in range(3)]
        # The chunk being computed: its token ids and weights; tok_s: the ids of the chunk whose
        # scatter-add is due (copied at a chunk's end, so the copy never waits on that DMA).
        tok_c = nl.ndarray((P, 1), dtype=i32, buffer=sbuf)
        tok_s = nl.ndarray((P, 1), dtype=i32, buffer=sbuf)
        af_c = nl.ndarray((P, 1), dtype=f32, buffer=sbuf)
        zero = nl.ndarray((P, D), dtype=bf16, buffer=sbuf)
        xT = nl.ndarray((P, KD, P), dtype=bf16, buffer=sbuf)
        h = nl.ndarray((P, 2 * H), dtype=f32, buffer=sbuf)
        g = nl.ndarray((P, H), dtype=f32, buffer=sbuf)
        m = nl.ndarray((P, H), dtype=bf16, buffer=sbuf)
        mT = nl.ndarray((P, KH, P), dtype=bf16, buffer=sbuf)
        y = nl.ndarray((P, D), dtype=f32, buffer=sbuf)
        if lean_glue:
            # vm: 1 for a token slot, 0 for a -1 slot; sp: T + slot + 1 where the slot is -1 (so
            # tok + sp = T + slot, the slot's padding row of the partial sums), else 0
            vm = [nl.ndarray((P, 1), dtype=f32, buffer=sbuf) for _ in range(3)]
            sp = [nl.ndarray((P, 1), dtype=i32, buffer=sbuf) for _ in range(3)]
            pad1 = nl.ndarray((P, 1), dtype=f32, buffer=sbuf)
            nisa.iota(dst=pad1, pattern=[[0, 1]], offset=T + 1, channel_multiplier=1)

        def zero_sums() -> None:
            nisa.memset(dst=zero, value=0.0)  # zero this core's partial sums
            for r in range(TP // P):
                nisa.dma_copy(dst=out[base + r * P : base + (r + 1) * P, 0:D], src=zero)

        if not lean_glue:
            zero_sums()

        def load_gate_up(e: int) -> None:
            # This core's half of the expert: gate columns core*H.., up columns I + core*H..; one
            # strided DMA per half over the KD row tiles.
            w = wgs[e % len(wgs)]
            for half, c0 in ((0, core * H), (1, inter + core * H)):
                nisa.dma_copy(
                    dst=w[0:P, 0:KD, half * H : (half + 1) * H],
                    src=wgu.ap([[row, P], [P * row, KD], [1, H]], offset=e * I2 + c0),
                    **dge,
                )

        def load_down(e: int) -> None:
            kf, r0 = H // P, core * H  # down rows core*H..: the whole tiles, then the rest
            if kf:
                nisa.dma_copy(
                    dst=wdn[0:P, 0:kf, 0:D],
                    src=wd.ap([[D, P], [P * D, kf], [1, D]], offset=(e * inter + r0) * D),
                    **dge,
                )
            if H % P:
                nisa.dma_copy(
                    dst=wdn[0 : H % P, kf, 0:D], src=wd[e, r0 + kf * P : r0 + H, 0:D], **dge
                )

        def fetch(s: int, e: int, r: int, j: Any = None) -> None:
            """Into input set s: the token ids of idx2 row r (+ j, at run time), their rows of x
            (padding slots: row T - 1) and their weights for expert e."""
            if j is None:
                nisa.dma_copy(dst=tok[s], src=idx2[r : r + 1, 0:P].reshape((P, 1)))
            else:
                nisa.dma_copy(
                    dst=tok[s],
                    src=idx2.ap(
                        pattern=[[1, P], [1, 1]], offset=r * P, scalar_offset=j, indirect_dim=0
                    ),
                )
            if lean_glue:  # -1 slots gather row 0, weigh 0 and add to row T + slot
                nisa.tensor_scalar(
                    dst=tok_x[s],
                    data=tok[s],
                    op0=nl.minimum,
                    operand0=T - 1,
                    op1=nl.maximum,
                    operand1=0,
                )
                nisa.tensor_scalar(dst=vm[s], data=tok[s], op0=nl.greater_equal, operand0=0)
                nisa.tensor_scalar(
                    dst=sp[s], data=tok[s], op0=nl.less, operand0=0, op1=nl.multiply, operand1=pad1
                )
            else:
                nisa.tensor_scalar(dst=tok_x[s], data=tok[s], op0=nl.minimum, operand0=T - 1)
            nisa.dma_copy(
                dst=xs[s],
                src=x.ap([[D, P], [1, D]], offset=0, vector_offset=tok_x[s], indirect_dim=0),
            )
            nisa.tensor_scalar(
                dst=addr[s],
                data=tok_x[s] if lean_glue else tok[s],
                op0=nl.multiply,
                operand0=EL,
                op1=nl.add,
                operand1=e,
            )
            nisa.dma_copy(
                dst=af[s],
                src=aff.ap([[1, P], [1, 1]], offset=0, vector_offset=addr[s], indirect_dim=0),
            )

        def scatter() -> None:
            # The computed chunk's rows into this core's partial sums (DMA read-modify-write).
            dst = out.ap([[D, P], [1, D]], offset=base * D, vector_offset=tok_s, indirect_dim=0)
            nisa.dma_compute(dst=dst, srcs=[dst, y], reduce_op=nl.add)

        def chunk(s: int, e: int, nxt: Any, pending: bool) -> None:
            """One chunk of expert e from input set s. `nxt()` issues the next chunks' fetches once
            set s's rows are transposed; `pending`: the previous chunk's scatter-add is due."""
            if not prefetch and s == 1:
                nxt()  # the fetch of this very chunk, then wait for it
            if pending:
                scatter()
            if lean_glue:
                nisa.tensor_tensor(dst=tok_c, data1=tok[s], data2=sp[s], op=nl.add)
                nisa.tensor_tensor(dst=af_c, data1=af[s], data2=vm[s], op=nl.multiply)
            else:
                nisa.tensor_copy(dst=tok_c, src=tok[s])
                nisa.tensor_copy(dst=af_c, src=af[s])
            for k in range(KD):
                tp = nl.ndarray((P, P), dtype=bf16, buffer=nl.psum)
                nisa.nc_matmul(
                    dst=tp,
                    stationary=xs[s][0:P, k * P : (k + 1) * P],
                    moving=ident,
                    is_transpose=True,
                )
                nisa.tensor_copy(dst=xT[0:P, k, 0:P], src=tp)
            if prefetch:
                nxt()
            w = wgs[e % len(wgs)]
            for n0 in range(0, 2 * H, PSUM_F):
                nsz = min(PSUM_F, 2 * H - n0)
                ps = nl.ndarray((P, PSUM_F), dtype=f32, buffer=nl.psum)
                for k in range(KD):
                    nisa.nc_matmul(
                        dst=ps[0:P, 0:nsz],
                        stationary=xT[0:P, k, 0:P],
                        moving=w[0:P, k, n0 : n0 + nsz],
                        accumulate=(k > 0),
                    )
                nisa.tensor_copy(dst=h[0:P, n0 : n0 + nsz], src=ps[0:P, 0:nsz])
            nisa.activation(dst=g, op=nl.gelu_apprx_tanh, data=h[0:P, 0:H], scale=1.0)
            nisa.tensor_tensor(dst=m, data1=g, data2=h[0:P, H : 2 * H], op=nl.multiply)
            for k in range(KH):
                ksz = min(P, H - k * P)
                tp2 = nl.ndarray((P, P), dtype=bf16, buffer=nl.psum)
                nisa.nc_matmul(
                    dst=tp2[0:ksz, 0:P],
                    stationary=m[0:P, k * P : k * P + ksz],
                    moving=ident,
                    is_transpose=True,
                )
                nisa.tensor_copy(dst=mT[0:ksz, k, 0:P], src=tp2[0:ksz, 0:P])
            for n0 in range(0, D, PSUM_F):
                nsz = min(PSUM_F, D - n0)
                ps2 = nl.ndarray((P, PSUM_F), dtype=f32, buffer=nl.psum)
                for k in range(KH):
                    ksz = min(P, H - k * P)
                    nisa.nc_matmul(
                        dst=ps2[0:P, 0:nsz],
                        stationary=mT[0:ksz, k, 0:P],
                        moving=wdn[0:ksz, k, n0 : n0 + nsz],
                        accumulate=(k > 0),
                    )
                nisa.tensor_scalar(
                    dst=y[0:P, n0 : n0 + nsz], data=ps2[0:P, 0:nsz], op0=nl.multiply, operand0=af_c
                )
            nisa.tensor_copy(dst=tok_s, src=tok_c)
            if not defer_scatter:
                scatter()

        # Each expert's first chunk runs as static code, outside the dynamic loop over the rest,
        # so the scheduler overlaps it with its neighbours (-19..-23 % measured). Each trip of a
        # dynamic loop is scheduled on its own, so the overlap across chunks is written out: a
        # chunk's fetch is issued one chunk ahead, its scatter-add one chunk behind, and the next
        # expert's gate/up weights load during the current expert (one rank, 16 local experts,
        # 1,280-6,144 tokens: -16..-32 %). Past an expert's count a chunk holds padding slots only
        # (weight 0, rows T..), which add nothing; the last prefetch of an expert reads idx's
        # padding chunk.
        # lean_glue: the first experts' weights load before the zeroing, which they don't wait on.
        load_gate_up(0)
        load_down(0)
        if lean_glue:
            if prefetch_weights and EL > 1:
                load_gate_up(1)
            zero_sums()
        pending = False
        for e in range(EL):
            if e:
                load_down(e)  # after expert e - 1's last down projection
                if not prefetch_weights:
                    load_gate_up(e)
            if prefetch_weights and e + 1 < EL and not (lean_glue and e == 0):
                load_gate_up(e + 1)
            cnt_d = nl.ndarray((1, 1), dtype=i32, buffer=sbuf)
            nisa.dma_copy(dst=cnt_d, src=nch[0:1, e : e + 1])
            cnt = nl.ndarray((1, 1), dtype=i32, buffer=sbuf)
            nisa.tensor_copy(dst=cnt, src=cnt_d)
            n_chunks = nisa.scalar_load(cnt)
            if lean_glue:  # nch holds the token count: ceil(count / P) chunks
                n_chunks = nisa.scalar_alu(n_chunks + (P - 1), P, op=nl.divide)

            def first(e: int = e) -> None:
                if prefetch and NCH > 1:
                    fetch(1, e, e * NCHX + 1)  # this expert's second chunk

            # Expert e's first chunk is fetched here, after expert e - 1's dynamic loop. Fetched
            # before that loop and read after it, the result came out wrong on the device, or the
            # core stopped on a PSUM collision, even into a buffer the loop never touches; the
            # simulator saw neither.
            fetch(2 * (e % 2), e, e * NCHX)
            chunk(2 * (e % 2), e, first, pending)
            pending = defer_scatter
            if NCH > 1:

                def trip(j: Any, e: int = e) -> None:
                    # chunk j from set 1; meanwhile chunk j + 1 into set 1 (prefetch), or chunk j
                    # itself first (no prefetch)
                    r = e * NCHX + (1 if prefetch else 0)
                    if lean_glue and prefetch and e == EL - 1:
                        # the last expert's last prefetch (never computed) would read past idx
                        j = nisa.scalar_alu(j, NCH - 2, op=nl.minimum)
                    chunk(1, e, lambda: fetch(1, e, r, j), defer_scatter)

                nl.fori_loop(1, n_chunks, trip)
        if pending:
            scatter()
        if ncores == 1:  # LNC=1: the one core's sums are the result (rows T.. are padding)
            return out
        # Both cores' partial sums into the result: after a barrier, each core adds the two halves
        # for every other 128-row tile.
        res = nl.ndarray((T, D), dtype=bf16, buffer=nl.shared_hbm)
        core_barrier(out, (0, 1))
        for r in range(core, T // P, 2):
            a = nl.ndarray((P, D), dtype=f32, buffer=sbuf)
            b = nl.ndarray((P, D), dtype=f32, buffer=sbuf)
            nisa.dma_copy(dst=a, src=out[r * P : (r + 1) * P, 0:D])
            nisa.dma_copy(dst=b, src=out[TP + r * P : TP + (r + 1) * P, 0:D])
            sm = nl.ndarray((P, D), dtype=bf16, buffer=sbuf)
            nisa.tensor_tensor(dst=sm, data1=a, data2=b, op=nl.add)
            nisa.dma_copy(dst=res[r * P : (r + 1) * P, 0:D], src=sm)
        return res

    return routed_kernel


def _kernels() -> tuple[Any, Any]:
    """The wrapped kernels, built once. Call it before torch.compile traces routed_experts: on
    Python 3.12, Dynamo can't trace wrap_nki's inspect.signature of the kernel (it reads the
    function's module globals: "SourcelessBuilder.create does not know how to wrap
    SourceFileLoader"); Python 3.14's inspect traces."""
    if not _CACHE:
        import nki
        from nkilib.core.subkernels.find_nonzero_indices import find_nonzero_indices
        from torch_neuronx.nki_hop import wrap_nki

        _CACHE["fnz"] = wrap_nki(nki.jit()(find_nonzero_indices))
        _CACHE["experts"] = wrap_nki(_build_kernel(lnc(), lean_glue=lean_glue()))
    return _CACHE["fnz"], _CACHE["experts"]


def routed_experts(x: Any, comb: Any, e_gu: Any, e_down: Any) -> Any:
    """x [T, D] (bf16), comb [T, EL] float32 routing weights (0 where the expert isn't in the
    token's top k), e_gu [D, EL', 2I], e_down [EL', I, D] (EL' >= EL: the first EL slots run):
    sum_e comb[:, e] * expert_e(x) as bf16 [T, D], computing each expert on its routed tokens
    only."""
    import torch

    fnz, experts = _kernels()
    t, d = x.shape
    el = comb.shape[1]
    n = lnc()
    # find_nonzero_indices holds a whole chunk of tokens in each SBUF partition (8 bytes per token):
    # past ~24K tokens one chunk overflows it (NCC_INKI016).
    if t > ROWS_MAX and n == 1:
        # Its multi-chunk path needs LNC=2, so at LNC=1 long prompts run in equal slices of at
        # most ROWS_MAX rows (rows are independent; each slice reloads the experts' weights).
        k = -(-t // ROWS_MAX)
        step = -(-t // (k * P)) * P
        return torch.cat(
            [
                routed_experts(x[r : r + step], comb[r : r + step], e_gu, e_down)
                for r in range(0, t, step)
            ]
        )
    # At LNC=2, chunks of FNZ_CHUNK tokens, the prompt padded to whole chunks (pad rows weigh 0).
    chunk = FNZ_CHUNK if t > ROWS_MAX else -(-t // P) * P
    tp = -(-t // chunk) * chunk  # whole 128-token tiles for the chunk tables
    dv = x.device
    if tp != t:
        x = torch.cat([x, torch.zeros(tp - t, d, dtype=x.dtype, device=dv)])
        comb = torch.cat([comb, torch.zeros(tp - t, el, dtype=comb.dtype, device=dv)])
    mask = (comb != 0).to(torch.float32)
    idx, counts = fnz[n](
        input_tensor=mask,
        col_start_id=torch.zeros(1, dtype=torch.int32, device=dv),
        n_cols=el,
        chunk_size=chunk,
    )
    if lean_glue():  # the kernel reads the -1 slots as padding and rounds the counts up itself
        return experts[(n,)](
            x.to(torch.bfloat16),
            idx,
            counts.reshape(1, el),
            comb.to(torch.float32).reshape(-1, 1),
            e_gu,
            e_down,
        )[:t]
    pad = (tp + torch.arange(tp, device=dv, dtype=torch.int32) % P)[None, :].expand(el, tp)
    idx = torch.where(idx < 0, pad, idx).reshape(el, tp // P, P)
    # One more chunk of padding per expert: the kernel prefetches a chunk past the expert's last.
    idx = torch.cat([idx, (tp + torch.arange(P, device=dv, dtype=torch.int32)).expand(el, 1, P)], 1)
    nch = torch.ceil(counts.to(torch.float32) / P).to(torch.int32).reshape(1, el)
    aff = torch.cat([comb.to(torch.float32), torch.zeros(P, el, device=dv)]).reshape(-1, 1)
    return experts[(n,)](x.to(torch.bfloat16), idx, nch, aff, e_gu, e_down)[:t]


def routed_experts_reference(x: Any, comb: Any, e_gu: Any, e_down: Any) -> Any:
    """What routed_experts computes, in plain torch (any device): each local expert on the rows
    routed to it only, scaled by their weights and summed, in float32 [T, D]."""
    import torch

    t, d = x.shape
    i = e_gu.shape[2] // 2
    out = torch.zeros(t, d, dtype=torch.float32, device=x.device)
    for e in range(comb.shape[1]):
        rows = (comb[:, e] != 0).nonzero().flatten()
        if rows.numel() == 0:
            continue
        g = torch.matmul(x[rows], e_gu[:, e])
        a = torch.nn.functional.gelu(g[:, :i], approximate="tanh") * g[:, i:]
        y = torch.matmul(a.to(x.dtype), e_down[e]).float() * comb[rows, e, None].float()
        out.index_add_(0, rows, y)
    return out
