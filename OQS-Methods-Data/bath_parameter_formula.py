"""Frozen explicit bath-only formula for TEMPO ``dt`` and ``tcut``.

This module is fitted once to ``bath_parameter_dataset.csv`` at tolerance
1e-3. It does not read that dataset at runtime.

At finite temperature, ``dt`` is selected from OQuPy's dyadic refinement grid
and ``tcut`` uses a cubic basis built from the two physical bath time scales
``memory`` and ``beta/(2*pi)``. Exact zero temperature uses a separate dyadic
``dt`` classifier and retains the accurate quadratic ``tcut`` branch, selected
by ``beta=math.inf``.

This is a workload heuristic, not a convergence certificate. OQuPy's adaptive
correlation grid changes in dyadic jumps, so a smooth quadratic formula cannot
reproduce every guessed value exactly.
"""
from __future__ import annotations

import math


TOLERANCE = 1e-3
RIDGE = 1e-3
TRAINING_ROWS = 1000
FINITE_TRAINING_ROWS = 800
ZERO_TRAINING_ROWS = 200
TRAINING_RANGES = {
    "finite_beta": (0.25, 50.0),
    "memory": (0.02, 2.0),
    "s": (0.8, 3.0),
    "alpha": (0.05, 1.0),
}

# phi_j names, in the exact row order used by THETA.
FEATURE_NAMES = (
    # Finite-temperature branch, multiplied implicitly by 1[z_T=0].
    "finite:1", "finite:log_beta", "finite:log_memory", "finite:s",
    "finite:log_alpha", "finite:log_beta^2", "finite:log_memory^2",
    "finite:s^2", "finite:log_alpha^2", "finite:log_beta*log_memory",
    "finite:log_beta*s", "finite:log_beta*log_alpha",
    "finite:log_memory*s", "finite:log_memory*log_alpha",
    "finite:s*log_alpha",
    # Exact-zero-temperature branch, multiplied implicitly by 1[z_T=1].
    "zero:1", "zero:log_memory", "zero:s", "zero:log_alpha",
    "zero:log_memory^2", "zero:s^2", "zero:log_alpha^2",
    "zero:log_memory*s", "zero:log_memory*log_alpha",
    "zero:s*log_alpha",
)

# Rows j correspond to FEATURE_NAMES. Columns k are [log(dt), log(tcut)].
THETA = (
    (-0.987485986048,  3.766805373410),
    (-0.533672999172, -0.645682144960),
    ( 1.415913333400,  1.452745318550),
    (-0.939614921968, -0.411335337742),
    ( 0.057936646401,  0.100533355773),
    ( 0.164591634331,  0.183135743632),
    ( 0.139413350232,  0.143992981642),
    ( 0.097025906245, -0.103622689854),
    (-0.001686120007,  0.007764335983),
    (-0.386889651672, -0.425516132867),
    ( 0.101934448301,  0.112427129114),
    ( 0.007340257609,  0.005475691257),
    (-0.073060766680, -0.068807147021),
    ( 0.030770599905,  0.030661945803),
    (-0.007873924635, -0.017749742615),
    ( 1.370447047870,  6.790625566590),
    ( 1.023335036680,  1.005332783600),
    (-3.475024989240, -3.471021210880),
    ( 0.042214586538,  0.007803251105),
    ( 0.008372835914,  0.002586259199),
    ( 0.762398195932,  0.584582654503),
    ( 0.016730144680,  0.005989049357),
    ( 0.012396802015,  0.003435070675),
    ( 0.009319648596,  0.000461390943),
    ( 0.015681413586,  0.007438309823),
)


def _total_degree_exponents(
    dimension: int, degree: int,
) -> tuple[tuple[int, ...], ...]:
    """Return exponent tuples in the same order used during fitting."""
    result: list[tuple[int, ...]] = []

    def append_compositions(prefix: tuple[int, ...], left: int) -> None:
        if len(prefix) == dimension - 1:
            result.append(prefix + (left,))
            return
        for exponent in range(left + 1):
            append_compositions(prefix + (exponent,), left - exponent)

    for total in range(degree + 1):
        append_compositions((), total)
    return tuple(result)


# For finite T, q = [log(tau_fast), log(tau_slow),
#                    log(tau_T/memory), s, log(alpha)], where
# tau_T = beta/(2*pi).  All monomials in q of total degree <= 3 are used.
FINITE_TCUT_EXPONENTS = _total_degree_exponents(5, 3)

# log(tcut) = sum_j FINITE_TCUT_THETA[j] * product_i q_i**p[j,i]
FINITE_TCUT_THETA = (
    4.22982639388, -0.362363087288, -0.740616074794, -0.415138309598,
    -1.19865498432, 2.76724454907, 0.0385768270728, 0.377594938859,
    0.129327841427, -0.0713274287822, -0.679135347877, 0.863735983584,
    0.160819540809, 0.315757787751, 0.337273601804, 0.0830329939754,
    -0.0113171530827, -0.713563997076, -0.337902651299,
    -0.283391694099, 0.213919600684, 0.0178937504755, 0.0678785487476,
    -0.0329885188216, -0.0660988245801, 0.00188015947322,
    0.0105895368877, 0.160468322681, -0.0130616648107,
    -0.0666410233546, -0.0303528510678, -0.00263321232935,
    -0.0337042071856, 0.0334647380259, 0.0166882917502, 0.060003933336,
    -0.0933015958169, 0.022387483543, 0.00546356758313,
    -0.00966769660233, -0.0052031832501, 0.049262460646,
    0.0224877051524, 0.0252197190617, -0.0196235068527,
    -0.0478363945665, 0.115944837307, 0.00944125966854,
    0.00942696803946, 0.010568604416, 0.0223177505157,
    -0.0165666306818, -0.0532506533191, 0.000452050786574,
    -0.0434629122752, 0.0067012646175,
)

# One-vs-rest scores for the six OQuPy refinement levels. Rows use the same
# finite-temperature cubic features; columns correspond to L = 0,...,5.
FINITE_DT_LEVEL_THETA = (
    (0.0987756567973,1.44793785194,0.262164493781,-0.394687433163,-0.29022104808,-0.123969521271),
    (0.0179110785929,0.0240513198389,-0.271800721718,0.0988168862253,-0.025765828066,0.156787265127),
    (-0.203935095455,-0.219610618546,-0.136029349341,0.28405968877,0.0605705245915,0.21494484998),
    (-0.0706814839278,-0.531408686548,0.346844671459,0.134237119638,0.149039502425,-0.0280311230467),
    (0.0846472685235,-1.30115301261,0.11256109172,0.584827263785,0.451388609049,0.0677287795368),
    (-0.0803217433312,1.09350262835,0.339975909445,-0.472015300616,-0.723957352838,-0.157184141009),
    (0.00238092988161,0.0812955103751,-0.154416946182,0.140348668639,-0.11465497566,0.0450468129464),
    (-0.0177434844475,0.0828464656496,0.0363787014112,0.0518109275173,-0.0821001026762,-0.0711925074543),
    (0.146747627115,-0.228037521094,0.170072689772,0.0537446008126,0.00773553736804,-0.150262933973),
    (0.000296709325666,0.000364697586003,-0.0420704084498,-0.00592505898848,0.0362664844367,0.0110675760899),
    (0.147096022367,-0.385669489016,0.00816789241436,0.150297875137,0.0414360483154,0.0386716507821),
    (0.0528469131673,0.237821968748,0.137661539208,-0.127672660077,-0.238887424974,-0.0617703360728),
    (-0.00358113161719,-0.0324217134583,0.163580736675,-0.0340946279537,-0.0829907626602,-0.0104925009851),
    (-0.189067914807,0.830250275174,-0.467079177508,-0.28409838709,0.0227808596346,0.0872143445961),
    (-0.0429355343963,0.348228866984,-0.157553295508,-0.108737176615,-0.0479642853673,0.00896142490226),
    (-0.00526462244776,0.0926262148186,-0.0122813411216,-0.0685191351551,-0.0327353622337,0.0261742461401),
    (0.00208898260375,0.0253690289622,-0.0421684680035,-0.037101759854,0.0329087538172,0.0189034624743),
    (0.19267931012,-0.708362333047,0.199360147505,0.257225361004,0.111282203542,-0.052184689125),
    (0.0645251190214,-0.450020974967,0.221031864138,0.167688568572,0.0130501115818,-0.0162746883467),
    (-0.0175855862516,-0.0952129453334,-0.0233249795388,0.0558647710367,0.0660685914314,0.0141901486545),
    (0.0229403630942,-0.0452301367343,0.103292921222,0.0525760171777,-0.0740148798631,-0.0595642848957),
    (0.00109097386837,0.0137872439735,-0.01784776628,0.0239185666825,-0.0277378762799,0.00678885803557),
    (0.00249879037072,0.00278935891268,0.0384544155606,-0.0204950400927,-0.0174985565925,-0.00574896815884),
    (0.00815060623327,-0.0178084255117,0.022251075963,-0.0267829994871,0.00434092649548,0.00984881630711),
    (-0.0305528721416,0.0475226275136,-0.022747966211,-0.0159171976912,-0.00562574797905,0.0273211565094),
    (0.00470231162266,-0.00830636277124,0.00291905015456,-0.00260484387919,-0.000653774936973,0.00394361981018),
    (0.00977747971534,-0.0123898893456,0.0117729473008,-0.00774119391583,-0.00233076349954,0.000911419744785),
    (-0.0468130471576,0.18173412482,-0.110002556735,-0.00946929551706,-0.0140703759578,-0.00137884945228),
    (0.00285541566782,-0.00449759528306,-0.0053360990694,-0.00194532304939,0.00913283688405,-0.000209235148508),
    (-0.0231803008185,0.0108752613931,-0.0349232785553,0.0512291429411,0.00474507692402,-0.00874590188527),
    (-0.000366791687149,-0.0175745997781,-0.00212129220264,0.0266024446047,-0.00405238442098,-0.00248737651321),
    (-0.00601854291098,-0.0118131035979,0.0190671970738,0.00984155094734,-0.00404798038586,-0.00702912112645),
    (-0.0118676713597,0.0103376373139,-0.0311387363666,0.0289051059776,0.0124742693787,-0.00871060494387),
    (0.0590943604298,-0.179963208082,0.128140173678,0.00749958830038,0.00149096335029,-0.0162618776768),
    (-0.00178579284396,0.0101740878112,-0.0021635954533,0.00331701689431,-0.0070851946061,-0.00245652180216),
    (0.0191421993304,-0.0657149830378,0.100358425662,-0.0410058380132,-0.0074871900338,-0.00529261390763),
    (-0.00161626362715,-0.0457020847154,-0.00231647515207,0.00928075515224,0.035880321127,0.00447374721607),
    (-0.000804205039069,0.00246238005646,0.00964839170977,-0.00318471991646,-0.00419433862998,-0.00392750818222),
    (0.00310490004486,-0.00757498710854,0.0117770691017,-0.00708162280214,0.00220559466501,-0.00243095390005),
    (0.00245928352975,0.00149975649637,-0.00480311017403,0.00172078886561,-0.000424822638591,-0.000451896081774),
    (-0.000814880795641,0.00133821419629,-0.00200379410641,-0.0110737877066,0.00868860406798,0.00386564434364),
    (0.0054173111169,0.00823243639862,0.00151938940894,-0.00587340706878,-0.00869956934661,-0.000596160509081),
    (0.0122235074227,-0.0120792863922,0.0116884577423,-0.00215068012717,-0.00434453052184,-0.00533746812376),
    (-0.0610394393483,0.156512009256,-0.102737460579,0.00946231570057,-0.00124031652777,-0.00095710850134),
    (0.00334671066572,-0.00140026531393,-0.00918672868176,-0.00508869713198,0.0131109049483,-0.000781924486385),
    (-0.0314992169581,0.0910333520823,-0.112138529155,0.0452819952525,0.0000336984881929,0.0072887002906),
    (-0.00184540536456,0.038812029646,0.00951260120723,0.00393337556617,-0.0360485992949,-0.014364001757),
    (-0.00107494903168,0.00304672971516,0.00615500266668,-0.00320174117292,-0.00484872442923,-0.0000763177449978),
    (0.00761640885937,-0.00190362831679,0.00262875240461,-0.020957459513,0.0113546945698,0.00126123199449),
    (-0.0000409300804787,0.00262454904373,0.0037102328091,-0.00436205568153,-0.00243305993959,0.0005012638541),
    (0.000824252757314,0.0160041126078,-0.00142826361229,-0.00997886869156,-0.00660827022082,0.0011870371582),
    (0.00150972264396,-0.00086651600277,-0.00267448543799,-0.00516408543453,0.00362972668388,0.00356563754594),
    (-0.0110523831143,0.0146429918095,-0.0414428427751,0.016395846739,0.0252488713665,-0.00379248402471),
    (-0.00290793533383,-0.0138252583224,0.0101022835561,0.0161575443619,-0.00849368157482,-0.00103295268963),
    (0.000847122688488,-0.015032073739,-0.00316920825337,0.00039680549495,0.0139751766222,0.00298217719177),
    (-0.000975412803019,-0.00725623025788,0.00460244825523,0.0147058551894,-0.00148997585077,-0.00958668453586),
)

# At exact zero temperature the generated data uses analysis_end=100*memory
# and contains refinement levels L=2,3,4. The cubic variables are
# [log(memory), s, log(alpha)]. Columns correspond to L=2,3,4.
ZERO_DT_EXPONENTS = _total_degree_exponents(3, 3)
ZERO_DT_LEVEL_THETA = (
    (5.67802405982,-2.52805433142,-2.15618687382),
    (-0.0948133013511,0.711388916498,-0.618587349097),
    (-8.26533040561,5.93836079533,2.3359926402),
    (-0.178387203672,0.464525494443,-0.286502660106),
    (-0.0611637415135,0.351725377525,-0.291033405939),
    (-0.0528371728239,-0.0384750838246,0.0925410413193),
    (3.82260638496,-3.40407648303,-0.422864341891),
    (-0.0560278486201,0.186576603974,-0.130677735454),
    (0.0462317558888,0.00956936244185,-0.0556060496951),
    (-0.0613311744432,0.186546418379,-0.125248688971),
    (0.00998777733193,0.00659894112802,-0.0166101088626),
    (0.0294092667106,-0.101057019955,0.0717980946161),
    (0.0263510556847,-0.0465719480281,0.0200377484228),
    (-0.571499818411,0.582265546471,-0.0100844772737),
    (-0.0191917152089,0.0358431684429,-0.0166726976653),
    (-0.0101428353083,0.0156882310031,-0.00553971975544),
    (-0.00437827317316,-0.0323614726935,0.0367142659603),
    (-0.00689801677504,0.0321582429678,-0.0252731582159),
    (0.0140294485016,-0.0469890554567,0.0329816575747),
    (-0.00240348731004,0.00171348284283,0.000697292178299),
)

assert (
    len(FINITE_TCUT_EXPONENTS)
    == len(FINITE_TCUT_THETA)
    == len(FINITE_DT_LEVEL_THETA)
    == 56
)
assert len(ZERO_DT_EXPONENTS) == len(ZERO_DT_LEVEL_THETA) == 20


def feature_vector(
    beta: float, memory: float, s: float, alpha: float,
    *, check_range: bool = True,
) -> tuple[float, ...]:
    """Return the explicit 25-component basis vector ``phi``."""
    beta = float(beta)
    memory = float(memory)
    s = float(s)
    alpha = float(alpha)
    if memory <= 0 or s <= 0 or alpha <= 0:
        raise ValueError("memory, s, and alpha must be positive")
    zero_temperature = math.isinf(beta)
    if not zero_temperature and (not math.isfinite(beta) or beta <= 0):
        raise ValueError("beta must be positive and finite, or +inf for T=0")
    if check_range:
        for name, value in (("memory", memory), ("s", s), ("alpha", alpha)):
            low, high = TRAINING_RANGES[name]
            if not low <= value <= high:
                raise ValueError(f"{name}={value} is outside training range [{low}, {high}]")
        if not zero_temperature:
            low, high = TRAINING_RANGES["finite_beta"]
            if not low <= beta <= high:
                raise ValueError(f"beta={beta} is outside training range [{low}, {high}]")

    m = math.log(memory)
    a = math.log(alpha)
    if zero_temperature:
        zero = (1.0, m, s, a, m*m, s*s, a*a, m*s, m*a, s*a)
        return (0.0,) * 15 + zero

    b = math.log(beta)
    finite = (
        1.0, b, m, s, a, b*b, m*m, s*s, a*a,
        b*m, b*s, b*a, m*s, m*a, s*a,
    )
    return finite + (0.0,) * 10


def finite_tcut_feature_vector(
    beta: float, memory: float, s: float, alpha: float,
) -> tuple[float, ...]:
    """Return the finite-temperature, two-timescale cubic basis."""
    tau_temperature = beta / (2.0 * math.pi)
    q = (
        math.log(min(memory, tau_temperature)),
        math.log(max(memory, tau_temperature)),
        math.log(tau_temperature / memory),
        s,
        math.log(alpha),
    )
    return tuple(
        math.prod(value**power for value, power in zip(q, exponents))
        for exponents in FINITE_TCUT_EXPONENTS
    )


def zero_dt_feature_vector(
    memory: float, s: float, alpha: float,
) -> tuple[float, ...]:
    """Return the exact-zero-temperature cubic basis for the dt level."""
    q = (math.log(memory), s, math.log(alpha))
    return tuple(
        math.prod(value**power for value, power in zip(q, exponents))
        for exponents in ZERO_DT_EXPONENTS
    )


def guess_dt_tcut(
    beta: float, memory: float, s: float, alpha: float,
    *, check_range: bool = True,
) -> tuple[float, float]:
    """Evaluate the frozen formula and return ``(dt, tcut)``."""
    phi = feature_vector(beta, memory, s, alpha, check_range=check_range)
    if math.isinf(float(beta)):
        log_tcut = sum(phi_j * theta_j[1] for phi_j, theta_j in zip(phi, THETA))
        zero_dt_phi = zero_dt_feature_vector(
            float(memory), float(s), float(alpha),
        )
        level_scores = tuple(
            sum(
                phi_j * theta_j[level_index]
                for phi_j, theta_j in zip(zero_dt_phi, ZERO_DT_LEVEL_THETA)
            )
            for level_index in range(3)
        )
        refinement_level = 2 + max(range(3), key=level_scores.__getitem__)
        dt = 100.0 * float(memory) / (80.0 * 2**refinement_level)
        return dt, math.exp(log_tcut)

    beta = float(beta)
    memory = float(memory)
    finite_phi = finite_tcut_feature_vector(
        beta, memory, float(s), float(alpha),
    )
    level_scores = tuple(
        sum(
            phi_j * theta_j[level]
            for phi_j, theta_j in zip(finite_phi, FINITE_DT_LEVEL_THETA)
        )
        for level in range(6)
    )
    refinement_level = max(range(6), key=level_scores.__getitem__)
    tau_slow = max(memory, beta / (2.0 * math.pi))
    dt = 20.0 * tau_slow / (80.0 * 2**refinement_level)
    log_tcut = sum(
        phi_j * theta_j
        for phi_j, theta_j in zip(finite_phi, FINITE_TCUT_THETA)
    )
    return dt, math.exp(log_tcut)


__all__ = [
    "FEATURE_NAMES", "THETA", "TOLERANCE", "RIDGE", "TRAINING_ROWS",
    "FINITE_TRAINING_ROWS", "ZERO_TRAINING_ROWS", "TRAINING_RANGES",
    "FINITE_TCUT_EXPONENTS", "FINITE_TCUT_THETA", "FINITE_DT_LEVEL_THETA",
    "ZERO_DT_EXPONENTS", "ZERO_DT_LEVEL_THETA", "feature_vector",
    "finite_tcut_feature_vector", "zero_dt_feature_vector", "guess_dt_tcut",
]
