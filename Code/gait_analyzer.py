import os
import csv
import numpy as np
import datetime as dt
from collections import Counter
from scipy.signal import butter, filtfilt, find_peaks
from scipy.interpolate import CubicSpline
import config


# Corespondenta OpenPose BODY25 (PDF Fig. 1) -> MediaPipe 33 Landmarks
MP = {
    "nose": 0,          # KP0
    "l_shoulder": 11,   # KP5
    "r_shoulder": 12,   # KP2
    "l_hip": 23,        # KP12
    "r_hip": 24,        # KP9
    "l_knee": 25,       # KP13
    "r_knee": 26,       # KP10
    "l_ankle": 27,      # KP14
    "r_ankle": 28,      # KP11
    "l_heel": 29,       # KP21
    "r_heel": 30,       # KP24
    "l_toe": 31,        # KP19 / KP20
    "r_toe": 32,        # KP22 / KP23
}

EVGS_PARAM_NAMES = [
    "1. Initial Contact in Stance",
    "2. Heel Lift in Stance",
    "3. Max Ankle Dorsiflexion in Stance",
    "4. Hind-foot Varus/Valgus in Stance",
    "5. Foot Rotation in Stance",
    "6. Foot Clearance in Swing",
    "7. Max Ankle Dorsiflexion in Swing",
    "8. Knee Progression Angle in Mid-Stance",
    "9. Peak Knee Extension in Stance",
    "10. Knee Position in Terminal Swing",
    "11. Peak Knee Flexion in Swing",
    "12. Peak Hip Extension in Stance",
    "13. Peak Hip Flexion during Swing",
    "14. Pelvic Obliquity at Mid-Stance",
    "15. Pelvic Rotation at Mid-Stance",
    "16. Peak Sagittal Trunk Position in Stance",
    "17. Maximum Trunk Lateral Shift",
]

PARAM_VIEW_SOURCE = {
    1: "Sagittal (IC)",
    2: "Sagittal (MSt)",
    3: "Sagittal (TSt / Opp FS)",
    4: "Coronal Rear (MSt)",
    5: "Coronal Frontal (MSt)",
    6: "Sagittal (MSw / Opp MSt)",
    7: "Sagittal (MSw / Opp MSt)",
    8: "Coronal Frontal (MSt)",
    9: "Sagittal (TSt / Opp FS)",
    10: "Sagittal (IC)",
    11: "Sagittal (MSw / Opp MSt)",
    12: "Sagittal (TSt / Opp FS)",
    13: "Sagittal (IC)",
    14: "Coronal Frontal (MSt)",
    15: "Sagittal (MSt)",
    16: "Sagittal (MSt)",
    17: "Coronal Frontal (MSt)",
}


def _mode_score(scores_list):
    """Returneaza cel mai frecvent scor (modul), conform Sectiunii 2.2.2 din articol."""
    valid = [int(s) for s in scores_list if s is not None and not np.isnan(s)]
    if not valid:
        return None
    counts = Counter(valid)
    max_freq = max(counts.values())
    candidates = sorted([k for k, v in counts.items() if v == max_freq])
    return candidates[-1]


def _wrap_deg(angle_deg):
    """Normalizeaza un unghi in intervalul [-180, 180]."""
    return (angle_deg + 180.0) % 360.0 - 180.0


def _slope(p1, p2):
    """Ecuatiile (2), (4), (6), (8): m = (y2 - y1) / (x2 - x1) cu protectie la impartire cu zero."""
    dx = p2[:, 0] - p1[:, 0]
    dy = p2[:, 1] - p1[:, 1]
    safe_dx = np.where(np.abs(dx) < 1e-6, np.where(dx >= 0, 1e-6, -1e-6), dx)
    return dy / safe_dx


def _angle_between_slopes_deg(m_a, m_b):
    """
    Formula unghiului dintre doua drepte din Ecuatiile (7), (9) si Appendix B:
    Angle = arctan(|(m_a - m_b) / (1 + m_a * m_b)|) * (180 / pi)
    """
    denom = 1.0 + (m_a * m_b)
    safe_denom = np.where(np.abs(denom) < 1e-6, np.where(denom >= 0, 1e-6, -1e-6), denom)
    return np.degrees(np.arctan(np.abs((m_a - m_b) / safe_denom)))


def _unit_vector_angle_deg(vec, ref_vec):
    """
    Formula din Appendix B:
    Angle = (arctan2(vec[1], vec[0]) - arctan2(ref_vec[1], ref_vec[0])) * 180 / pi
    """
    norm = np.linalg.norm(vec, axis=1, keepdims=True)
    u = vec / np.where(norm < 1e-6, 1e-6, norm)
    ang = np.degrees(np.arctan2(u[:, 1], u[:, 0]) - np.arctan2(ref_vec[1], ref_vec[0]))
    return _wrap_deg(ang)


class SingleVideoProcessor:
    """
    Proceseaza un singur videoclip .mp4 conform formulelor exacte (Ec. 1-9)
    si pseudocodului din Appendix B (Ramesh et al., Sensors 2023).
    """

    def __init__(self, video_name, fps=30.0, frame_height=1080):
        self.video_name = video_name
        self.fps = fps if fps > 1.0 else 30.0
        self.frame_height = frame_height
        self.raw_frames = []

    def add_frame(self, kpts_33):
        if kpts_33 is not None:
            self.raw_frames.append(kpts_33.copy())

    def _preprocess_keypoints(self):
        """
        Pasii 3-5 din Appendix B & Sectiunea 2.1.1:
        1. Eliminare keypoints cu scor < 10% (CONF_THRESHOLD = 0.10)
        2. Umplere goluri <= 5 cadre prin Cubic Spline Interpolation
        3. Filtru Butterworth zero-phase, dual-pass (filtfilt), ordin 2, 12 Hz
        """
        n_frames = len(self.raw_frames)
        if n_frames < 20:
            return None

        data = np.array(self.raw_frames, dtype=np.float64)
        frames_idx = np.arange(n_frames)

        for kp in range(33):
            vis = data[:, kp, 2]
            invalid = vis < config.CONF_THRESHOLD
            if np.all(invalid):
                continue

            for coord in range(2):
                series = data[:, kp, coord].copy()
                series[invalid] = np.nan

                valid_mask = ~np.isnan(series)
                valid_indices = frames_idx[valid_mask]

                if len(valid_indices) >= 4:
                    cs = CubicSpline(valid_indices, series[valid_mask], extrapolate=False)
                    interp_series = series.copy()

                    # Identificam golurile consecutive si aplicam Cubic Spline doar pentru goluri <= 5 cadre
                    is_nan = np.isnan(series)
                    i = 0
                    while i < n_frames:
                        if is_nan[i]:
                            j = i
                            while j < n_frames and is_nan[j]:
                                j += 1
                            gap_len = j - i
                            if gap_len <= config.MAX_INTERP_GAP_FRAMES and i > 0 and j < n_frames:
                                interp_series[i:j] = cs(frames_idx[i:j])
                            i = j
                        else:
                            i += 1

                    # Daca mai raman goluri > 5 cadre sau la margini, le completam liniar/constant
                    # pentru ca filtrul Butterworth filtfilt sa nu propage NaN
                    rem_valid = ~np.isnan(interp_series)
                    if not np.all(rem_valid) and np.sum(rem_valid) >= 1:
                        interp_series = np.interp(frames_idx, frames_idx[rem_valid], interp_series[rem_valid])
                    series = interp_series
                elif len(valid_indices) >= 1:
                    series = np.interp(frames_idx, valid_indices, series[valid_mask])

                # Zero-phase, dual-pass, second-order 12 Hz Butterworth filter
                nyquist = 0.5 * self.fps
                cutoff = min(config.BUTTERWORTH_CUTOFF_HZ, nyquist * 0.85)
                if n_frames > 15 and cutoff > 1.0:
                    b, a = butter(config.BUTTERWORTH_ORDER, cutoff / nyquist, btype="low")
                    series = filtfilt(b, a, series)

                data[:, kp, coord] = series

        return data[:, :, :2]

    def detect_view_and_direction(self, kpts):
        """
        Pasii 6-7 din Appendix B (pag. 29) & Sectiunea 2.1.2 (pag. 4-5):
        - trunk_length = distanta euclidiana intre midshoulder (KP1) si midhip (KP8)
        - abs(trunk_length[0] - trunk_length[L-1]) < 99 px (scalat la rezolutie) => sagittal, altfel coronal
        - Coronal: trunk_length[0] - trunk_length[L-1] < 0 => frontal, altfel rear
        - Sagittal: nose_x[0] - nose_x[L-1] < 0 => left-to-right, altfel right-to-left
        """
        mid_shoulder = (kpts[:, MP["l_shoulder"]] + kpts[:, MP["r_shoulder"]]) / 2.0
        mid_hip = (kpts[:, MP["l_hip"]] + kpts[:, MP["r_hip"]]) / 2.0
        trunk_len = np.linalg.norm(mid_shoulder - mid_hip, axis=1)

        trunk_diff_signed = float(trunk_len[0] - trunk_len[-1])
        trunk_length_diff = abs(trunk_diff_signed)
        sagittal_thresh = config.SAGITTAL_TRUNK_DIFF_RATIO * self.frame_height

        if trunk_length_diff < sagittal_thresh:
            view = "sagittal"
            nose_x_diff = float(kpts[0, MP["nose"], 0] - kpts[-1, MP["nose"], 0])
            direction = "left-to-right" if nose_x_diff < 0 else "right-to-left"
        else:
            view = "coronal"
            direction = "frontal" if trunk_diff_signed < 0 else "rear"

        return view, direction

    def _detect_gait_events_and_strides(self, kpts, view, direction):
        """
        Pasii 8-9 din Appendix B (pag. 29-30), Ecuatia (1), Figura 4 si Flowchart Fig. 5:
        - Detecteaza right_foot_strike, left_foot_strike, right_foot_off, left_foot_off
        - Calculeaza toe_distances = sqrt((KP19_x - KP22_x)^2 + (KP19_y - KP22_y)^2) (Ec. 1)
        - Aloca structura completa a fiecarui pas (stride) cu r_midstance si l_midstance
        """
        n = len(kpts)
        mid_hip = (kpts[:, MP["l_hip"]] + kpts[:, MP["r_hip"]]) / 2.0
        min_peak_dist = max(int(0.35 * self.fps), 5)

        # Ecuatia (1): distanta euclidiana intre varfurile picioarelor (KP19 si KP22)
        toe_distances = np.linalg.norm(kpts[:, MP["l_toe"]] - kpts[:, MP["r_toe"]], axis=1)
        # Minimele locale ale distantei dintre degete = momentul cand picioarele trec unul pe langa altul (midstance / midswing)
        midstances, _ = find_peaks(-toe_distances, distance=max(int(0.22 * self.fps), 4))

        if view == "sagittal":
            # Pasul 8 din Appendix B: distanta relativa pe axa X fata de midhip (KP8) (metoda Zeni et al.)
            l_heel_rel = kpts[:, MP["l_heel"], 0] - mid_hip[:, 0]
            r_heel_rel = kpts[:, MP["r_heel"], 0] - mid_hip[:, 0]
            l_toe_rel = kpts[:, MP["l_toe"], 0] - mid_hip[:, 0]
            r_toe_rel = kpts[:, MP["r_toe"], 0] - mid_hip[:, 0]

            if direction == "right-to-left":
                # flip = TRUE pentru foot_strike, flip = FALSE pentru foot_off (Appendix B, pag. 30)
                left_foot_strike, _ = find_peaks(-l_heel_rel, distance=min_peak_dist, prominence=6)
                right_foot_strike, _ = find_peaks(-r_heel_rel, distance=min_peak_dist, prominence=6)
                left_foot_off, _ = find_peaks(l_toe_rel, distance=min_peak_dist, prominence=6)
                right_foot_off, _ = find_peaks(r_toe_rel, distance=min_peak_dist, prominence=6)
            else:
                left_foot_strike, _ = find_peaks(l_heel_rel, distance=min_peak_dist, prominence=6)
                right_foot_strike, _ = find_peaks(r_heel_rel, distance=min_peak_dist, prominence=6)
                left_foot_off, _ = find_peaks(-l_toe_rel, distance=min_peak_dist, prominence=6)
                right_foot_off, _ = find_peaks(-r_toe_rel, distance=min_peak_dist, prominence=6)
        else:
            # Figura 4 (pag. 6-7): in planul coronal, maximele locale ale toe_distances indica heel strikes,
            # iar picioarele se disting prin pozitia verticala relativa a calcaielor
            coronal_hs_peaks, _ = find_peaks(toe_distances, distance=min_peak_dist, prominence=4)
            l_fs_list, r_fs_list = [], []
            for pk in coronal_hs_peaks:
                # Piciorul care loveste solul este mai jos in imagine (Y mai mare) decat piciorul din spate
                if kpts[pk, MP["l_heel"], 1] >= kpts[pk, MP["r_heel"], 1]:
                    l_fs_list.append(pk)
                else:
                    r_fs_list.append(pk)

            # Fallback pe coordonatele Y ale calcaielor daca nu s-au detectat minim 2 contacte per picior
            if len(l_fs_list) < 2 or len(r_fs_list) < 2:
                left_foot_strike, _ = find_peaks(kpts[:, MP["l_heel"], 1], distance=min_peak_dist, prominence=3)
                right_foot_strike, _ = find_peaks(kpts[:, MP["r_heel"], 1], distance=min_peak_dist, prominence=3)
            else:
                left_foot_strike = np.array(l_fs_list, dtype=int)
                right_foot_strike = np.array(r_fs_list, dtype=int)

            left_foot_off, _ = find_peaks(-kpts[:, MP["l_toe"], 1], distance=min_peak_dist, prominence=3)
            right_foot_off, _ = find_peaks(-kpts[:, MP["r_toe"], 1], distance=min_peak_dist, prominence=3)

        # Alocarea evenimentelor pe pasi (Flowchart Fig. 5 & Pasul 9 din Appendix B, pag. 30)
        strides = []
        if len(left_foot_strike) > 0 and len(right_foot_strike) > 0:
            right_first = bool(left_foot_strike[0] > right_foot_strike[0])
            starts = right_foot_strike if right_first else left_foot_strike
            other_foot_strike = left_foot_strike if right_first else right_foot_strike

            if len(starts) >= 2:
                for i in range(len(starts) - 1):
                    cfs = int(starts[i])
                    nfs = int(starts[i + 1])
                    end = nfs - 1
                    if end - cfs < 8:
                        continue

                    poss_r_fo = right_foot_off[(right_foot_off > cfs) & (right_foot_off < nfs)]
                    poss_l_fo = left_foot_off[(left_foot_off > cfs) & (left_foot_off < nfs)]
                    poss_other_fs = other_foot_strike[(other_foot_strike > cfs) & (other_foot_strike < nfs)]
                    stride_mst = midstances[(midstances > cfs) & (midstances < end)]

                    # Daca lipsesc evenimente intermediare intr-un pas, estimam pozitia lor fiziologica in cadrul pasului
                    r_fs_val = cfs if right_first else (int(poss_other_fs[0]) if len(poss_other_fs) >= 1 else cfs + (end - cfs) // 2)
                    l_fs_val = (int(poss_other_fs[0]) if len(poss_other_fs) >= 1 else cfs + (end - cfs) // 2) if right_first else cfs

                    r_fo_val = int(poss_r_fo[0]) if len(poss_r_fo) >= 1 else min(n - 1, r_fs_val + int(0.60 * (end - cfs)))
                    l_fo_val = int(poss_l_fo[0]) if len(poss_l_fo) >= 1 else min(n - 1, l_fs_val + int(0.60 * (end - cfs)))

                    if len(stride_mst) >= 2:
                        mst0, mst1 = int(stride_mst[0]), int(stride_mst[1])
                    elif len(stride_mst) == 1:
                        mst0 = int(stride_mst[0])
                        mst1 = min(end, cfs + int(0.78 * (end - cfs)))
                    else:
                        mst0 = cfs + int(0.28 * (end - cfs))
                        mst1 = cfs + int(0.78 * (end - cfs))

                    r_mst_val = mst0 if right_first else mst1
                    l_mst_val = mst1 if right_first else mst0

                    strides.append({
                        "direction": direction,
                        "index": i,
                        "right_first": right_first,
                        "right_foot_strike": max(0, min(n - 1, r_fs_val)),
                        "right_foot_off": max(0, min(n - 1, r_fo_val)),
                        "left_foot_strike": max(0, min(n - 1, l_fs_val)),
                        "left_foot_off": max(0, min(n - 1, l_fo_val)),
                        "r_midstance": max(0, min(n - 1, r_mst_val)),
                        "l_midstance": max(0, min(n - 1, l_mst_val)),
                        "start": cfs,
                        "end": end,
                    })

        # Fallback daca clipul contine mai putin de 2 pasi completi
        if len(strides) == 0 and n >= 20:
            strides.append({
                "direction": direction,
                "index": 0,
                "right_first": True,
                "right_foot_strike": 0,
                "right_foot_off": int(0.60 * (n - 1)),
                "left_foot_strike": int(0.50 * (n - 1)),
                "left_foot_off": int(0.12 * (n - 1)),
                "r_midstance": int(0.28 * (n - 1)),
                "l_midstance": int(0.78 * (n - 1)),
                "start": 0,
                "end": n - 1,
            })

        return strides

    def _compute_coronal_frontal_scores(self, kpts, strides):
        """
        Sectiunea A din Appendix B (pag. 30-31): Coronal + Frontal View
        Parametrii: #17 Lateral Trunk Shift, #14 Pelvic Obliquity, #8 Knee Progression Angle, #5 Foot Rotation.
        """
        mid_shoulder = (kpts[:, MP["l_shoulder"]] + kpts[:, MP["r_shoulder"]]) / 2.0
        mid_hip = (kpts[:, MP["l_hip"]] + kpts[:, MP["r_hip"]]) / 2.0

        # (#17) Trunk = unit_vector(KP1 - KP8), verticala in sus [0, -1]
        trunk_vec = mid_shoulder - mid_hip
        trunk_lat_raw = _unit_vector_angle_deg(trunk_vec, np.array([0.0, -1.0]))

        # (#14) Hip = unit_vector(KP9 - KP12)
        hip_vec = kpts[:, MP["r_hip"]] - kpts[:, MP["l_hip"]]
        # Unghiul liniei soldurilor fata de orizontala [-1, 0] (in frontal, r_hip e in stanga imaginii, l_hip in dreapta)
        hip_angle_deg = _unit_vector_angle_deg(hip_vec, np.array([-1.0, 0.0]))

        # (#8 & #5) Pantele gambei (M1) si labei piciorului (M2) conform Appendix B pag. 31
        m1_l = _slope(kpts[:, MP["l_knee"]], kpts[:, MP["l_ankle"]])
        m2_l = _slope(kpts[:, MP["l_toe"]], kpts[:, MP["l_heel"]])
        ang_foot_l = np.degrees(np.arctan((m1_l - m2_l) / np.where(np.abs(1.0 + m1_l * m2_l) < 1e-6, 1e-6, 1.0 + m1_l * m2_l)))

        m1_r = _slope(kpts[:, MP["r_knee"]], kpts[:, MP["r_ankle"]])
        m2_r = _slope(kpts[:, MP["r_toe"]], kpts[:, MP["r_heel"]])
        ang_foot_r = np.degrees(np.arctan((m1_r - m2_r) / np.where(np.abs(1.0 + m1_r * m2_r) < 1e-6, 1e-6, 1.0 + m1_r * m2_r)))

        scores_L = {17: [], 14: [], 8: [], 5: []}
        scores_R = {17: [], 14: [], 8: [], 5: []}

        for st in strides:
            l_mst = st["l_midstance"]
            r_mst = st["r_midstance"]

            # --- #17 MST_Lateral_Trunk_Shift_L & R (Appendix B, pag. 30-31 & Sec. 2.1.3 pag. 13) ---
            # In frontal: inclinare spre piciorul de sprijin stang (L) -> +x in imagine; drept (R) -> -x in imagine
            x_tr_l = float(trunk_lat_raw[l_mst])
            s17_l = 2 if x_tr_l > 15.0 else (1 if (x_tr_l < 0.0 or (5.0 < x_tr_l <= 15.0)) else 0)
            scores_L[17].append(s17_l)

            x_tr_r = float(-trunk_lat_raw[r_mst])
            s17_r = 2 if x_tr_r > 15.0 else (1 if (x_tr_r < 0.0 or (5.0 < x_tr_r <= 15.0)) else 0)
            scores_R[17].append(s17_r)

            # --- #14 MST_Pelvic_Obliquity_L & R (Appendix B, pag. 31) ---
            x_hp_l = float(hip_angle_deg[l_mst])
            if -1.0 < x_hp_l < 6.0:
                s14_l = 0
            elif x_hp_l < -10.0 or x_hp_l > 15.0:
                s14_l = 2
            else:
                s14_l = 1
            scores_L[14].append(s14_l)

            x_hp_r = float(hip_angle_deg[r_mst])
            if -6.0 < x_hp_r < 1.0:
                s14_r = 0
            elif x_hp_r > 10.0 or x_hp_r < -15.0:
                s14_r = 2
            else:
                s14_r = 1
            scores_R[14].append(s14_r)

            # --- #8 MST_Knee_Progression_Angle_L & R (Appendix B, pag. 31) ---
            x_kp_l = float(ang_foot_l[l_mst])
            s8_l = 0 if (-25.0 <= x_kp_l <= 25.0) else 1
            scores_L[8].append(s8_l)

            x_kp_r = float(ang_foot_r[r_mst])
            s8_r = 0 if (-25.0 <= x_kp_r <= 25.0) else 1
            scores_R[8].append(s8_r)

            # --- #5 MST_Foot_Rotation_L & R (Appendix B, pag. 31) ---
            if x_kp_l > 45.0 or x_kp_l < -30.0:
                s5_l = 2
            elif (25.0 <= x_kp_l <= 45.0) or (-30.0 <= x_kp_l < -5.0):
                s5_l = 1
            else:
                s5_l = 0
            scores_L[5].append(s5_l)

            if x_kp_r < -45.0 or x_kp_r > 30.0:
                s5_r = 2
            elif (-45.0 <= x_kp_r < -25.0) or (5.0 < x_kp_r <= 30.0):
                s5_r = 1
            else:
                s5_r = 0
            scores_R[5].append(s5_r)

        return {
            "L": {p: _mode_score(vals) for p, vals in scores_L.items()},
            "R": {p: _mode_score(vals) for p, vals in scores_R.items()},
        }

    def _compute_coronal_rear_scores(self, kpts, strides):
        """
        Sectiunea B din Appendix B (pag. 31-32): Coronal + Rear View
        Parametrul #4: Hindfoot Valgus/Varus in Stance.
        """
        # Hindfoot = unit_vector(ankle - heel), labY = [0, 1] (Appendix B, pag. 31)
        hf_vec_l = kpts[:, MP["l_ankle"]] - kpts[:, MP["l_heel"]]
        hf_vec_r = kpts[:, MP["r_ankle"]] - kpts[:, MP["r_heel"]]

        foot_L_deg = _unit_vector_angle_deg(hf_vec_l, np.array([0.0, 1.0]))
        foot_R_deg = _unit_vector_angle_deg(hf_vec_r, np.array([0.0, 1.0]))

        scores_L = []
        scores_R = []

        def foot_score(x):
            if x < -15.0 or x > 10.0:
                return 2
            elif (-15.0 <= x < -6.0) or (1.0 < x <= 10.0):
                return 1
            else:
                return 0

        for st in strides:
            l_mst = st["l_midstance"]
            r_mst = st["r_midstance"]
            scores_L.append(foot_score(float(foot_L_deg[l_mst])))
            scores_R.append(foot_score(float(-foot_R_deg[r_mst])))

        return {
            "L": {4: _mode_score(scores_L)},
            "R": {4: _mode_score(scores_R)},
        }

    def _compute_sagittal_scores(self, kpts, direction, strides):
        """
        Sectiunea C din Appendix B (pag. 32-34) si Ecuatiile (2)-(9):
        Calculeaza cei 12 parametri sagitali (#13, #10, #1, #16, #15, #2, #12, #9, #3, #11, #7, #6)
        la evenimentele exacte specificate in Appendix B.
        """
        is_l2r = (direction == "left-to-right")
        forward_sign = 1.0 if is_l2r else -1.0
        target_leg = "R" if is_l2r else "L"

        mid_shoulder = (kpts[:, MP["l_shoulder"]] + kpts[:, MP["r_shoulder"]]) / 2.0
        mid_hip = (kpts[:, MP["l_hip"]] + kpts[:, MP["r_hip"]]) / 2.0

        # Selectam articulațiile piciorului evaluat (R in left-to-right, L in right-to-left)
        hip = kpts[:, MP["r_hip" if is_l2r else "l_hip"]]
        knee = kpts[:, MP["r_knee" if is_l2r else "l_knee"]]
        ankle = kpts[:, MP["r_ankle" if is_l2r else "l_ankle"]]
        heel = kpts[:, MP["r_heel" if is_l2r else "l_heel"]]
        toe = kpts[:, MP["r_toe" if is_l2r else "l_toe"]]

        # Articulatiile piciorului opus (pentru #6 MSW_Foot_Clearance)
        opp_knee = kpts[:, MP["l_knee" if is_l2r else "r_knee"]]
        opp_heel = kpts[:, MP["l_heel" if is_l2r else "r_heel"]]
        opp_toe = kpts[:, MP["l_toe" if is_l2r else "r_toe"]]

        # --- Ec. (2)-(5): Unghiul Soldului (Hip angle) ---
        # M = panta trunchiului (KP1 - KP8), M1 = -1/M (perpendiculara pe trunchi), M2 = panta coapsei (hip - knee)
        m_trunk = _slope(mid_shoulder, mid_hip)
        m1_perp_trunk = -1.0 / np.where(np.abs(m_trunk) < 1e-6, 1e-6, m_trunk)
        m2_thigh = _slope(hip, knee)
        hip_mag = 90.0 - _angle_between_slopes_deg(m2_thigh, m1_perp_trunk)
        # Pozitiv cand genunchiul este in fata soldului (flexie), negativ cand este in spate (extensie) (pag. 10)
        knee_in_front = (forward_sign * (knee[:, 0] - hip[:, 0])) >= 0.0
        theta_hip = np.where(knee_in_front, hip_mag, -hip_mag)

        # --- Ec. (6)-(7): Unghiul Genunchiului (Knee angle) ---
        # M1 = panta coapsei (hip - knee), M2 = panta gambei (knee - ankle)
        m3_shank = _slope(knee, ankle)
        knee_mag = _angle_between_slopes_deg(m2_thigh, m3_shank)
        # Pozitiv cand genunchiul este flexat inainte fata de axa sold-glezna, negativ in hiperextensie
        hip_to_ankle = ankle - hip
        hip_to_knee = knee - hip
        cross_z = forward_sign * (hip_to_knee[:, 0] * hip_to_ankle[:, 1] - hip_to_knee[:, 1] * hip_to_ankle[:, 0])
        theta_knee = np.where(cross_z >= 0.0, knee_mag, -knee_mag)

        # --- Ec. (6), (8), (9): Unghiul Gleznei (Ankle dorsiflexion / plantarflexion) ---
        # M3 = panta gambei (knee - ankle), M4 = panta talpii (toe - heel)
        m4_foot = _slope(toe, heel)
        shank_foot_ang = _angle_between_slopes_deg(m4_foot, m3_shank)
        # 90 deg intre gamba si talpa = 0 deg neutru; < 90 deg = dorsiflexie (+), > 90 deg = plantiflexie (-)
        theta_ankle = 90.0 - shank_foot_ang

        # --- (#1 & #2) Unghiul talpii fata de orizontala (elevatia varfului fata de calcai in directia de mers) ---
        foot_dx_fwd = forward_sign * (toe[:, 0] - heel[:, 0])
        foot_dy_up = heel[:, 1] - toe[:, 1]  # pozitiv cand varful e mai sus decat calcaiul (heel strike)
        foot_elev_deg = np.degrees(np.arctan2(foot_dy_up, np.where(np.abs(foot_dx_fwd) < 1e-6, 1e-6, foot_dx_fwd)))

        # --- (#16) Peak Sagittal Trunk: Trunk = unit_vector(KP1 - KP8), verticala in sus [0, -1] ---
        trunk_vec = mid_shoulder - mid_hip
        trunk_sag_deg = forward_sign * _unit_vector_angle_deg(trunk_vec, np.array([0.0, -1.0]))

        # --- (#15) Pelvic Rotation (Appendix B, pag. 33) ---
        pelvis_vec = (kpts[:, MP["r_hip"]] - kpts[:, MP["l_hip"]]) if is_l2r else (kpts[:, MP["l_hip"]] - kpts[:, MP["r_hip"]])
        pelvis_rot_deg = _unit_vector_angle_deg(pelvis_vec, np.array([0.0, 1.0]))

        # --- (#6) Distantele euclidiene fata de midhip (KP8) pentru Foot Clearance (Appendix B, pag. 34) ---
        fh = np.linalg.norm(heel - mid_hip, axis=1)
        sh = np.linalg.norm(opp_heel - mid_hip, axis=1)
        ft = np.linalg.norm(toe - mid_hip, axis=1)
        st_dist = np.linalg.norm(opp_toe - mid_hip, axis=1)
        ml = np.linalg.norm(0.5 * (opp_knee + opp_heel) - mid_hip, axis=1)

        s_pool = {p: [] for p in [1, 2, 3, 6, 7, 9, 10, 11, 12, 13, 15, 16]}

        for st in strides:
            # Cadrele exacte de evaluare din Appendix B (pag. 32-34):
            hs_frame = st["right_foot_strike"] if is_l2r else st["left_foot_strike"]
            opp_hs_frame = st["left_foot_strike"] if is_l2r else st["right_foot_strike"]
            fo_frame = st["right_foot_off"] if is_l2r else st["left_foot_off"]
            mst_frame = st["r_midstance"] if is_l2r else st["l_midstance"]
            msw_frame = st["l_midstance"] if is_l2r else st["r_midstance"]  # Midswing al piciorului evaluat

            # 1. (#13) IC_Peak_Hip_Flexion (Appendix B, pag. 32)
            x13 = float(theta_hip[hs_frame])
            if x13 > 60.0 or x13 <= 10.0:
                s_pool[13].append(2)
            elif (45.0 < x13 <= 60.0) or (10.0 < x13 <= 25.0):
                s_pool[13].append(1)
            else:
                s_pool[13].append(0)

            # 2. (#10) IC_Knee_Extension (Appendix B, pag. 32)
            x10 = float(theta_knee[hs_frame])
            if x10 > 30.0 or x10 <= -10.0:
                s_pool[10].append(2)
            elif (15.0 < x10 <= 30.0) or (-10.0 < x10 <= 5.0):
                s_pool[10].append(1)
            else:
                s_pool[10].append(0)

            # 3. (#1) IC_Initial_Contact (Sec. 2.1.3 pag. 12 & Appendix B pag. 32)
            x1 = float(foot_elev_deg[hs_frame])
            if x1 < 0.0:
                s_pool[1].append(2)
            elif 0.0 <= x1 <= 20.0:
                s_pool[1].append(1)
            else:
                s_pool[1].append(0)

            # 4. (#16) MST_Peak_Sagittal_Trunk (Appendix B, pag. 32)
            x16 = float(trunk_sag_deg[mst_frame])
            if x16 > 15.0:
                s_pool[16].append(2)
            elif x16 < -5.0 or (5.0 < x16 <= 15.0):
                s_pool[16].append(1)
            else:
                s_pool[16].append(0)

            # 5. (#15) MST_Pelvic_Rotation (Appendix B, pag. 33)
            x15 = float(pelvis_rot_deg[mst_frame])
            if x15 < -15.0 or x15 > 21.0:
                s_pool[15].append(2)
            elif (11.0 <= x15 <= 21.0) or (-15.0 <= x15 <= -6.0):
                s_pool[15].append(1)
            else:
                s_pool[15].append(0)

            # 6. (#2) MST_Heel_Lift (Sec. 2.1.3 pag. 12 & Appendix B pag. 33)
            a2 = float(foot_elev_deg[mst_frame])
            if -10.0 <= a2 <= 5.0:
                if mst_frame < fo_frame < opp_hs_frame:
                    s_pool[2].append(0)
                else:
                    s_pool[2].append(1)
            else:
                s_pool[2].append(2)

            # 7. (#12) TST_Peak_Hip_Extension (Appendix B, pag. 33 - evaluat la opp_hs_frame)
            x12 = float(theta_hip[opp_hs_frame])
            if x12 > 15.0 or x12 <= -35.0:
                s_pool[12].append(2)
            elif (0.0 < x12 <= 15.0) or (-35.0 < x12 <= -20.0):
                s_pool[12].append(1)
            else:
                s_pool[12].append(0)

            # 8. (#9) TST_Knee_Extension (Appendix B, pag. 33 - evaluat la opp_hs_frame)
            x9 = float(theta_knee[opp_hs_frame])
            if x9 > 25.0 or x9 <= -10.0:
                s_pool[9].append(2)
            elif (15.0 < x9 <= 25.0) or (-10.0 < x9 <= 0.0):
                s_pool[9].append(1)
            else:
                s_pool[9].append(0)

            # 9. (#3) TST_Ankle_Dorsiflexion (Appendix B, pag. 33-34 - evaluat la opp_hs_frame)
            x3 = float(theta_ankle[opp_hs_frame])
            if x3 > 40.0 or x3 <= -10.0:
                s_pool[3].append(2)
            elif (25.0 < x3 <= 40.0) or (-10.0 < x3 <= 5.0):
                s_pool[3].append(1)
            else:
                s_pool[3].append(0)

            # 10. (#11) MSW_Knee_Flexion (Appendix B, pag. 34 - evaluat la msw_frame)
            x11 = float(theta_knee[msw_frame])
            if x11 > 85.0 or x11 <= 35.0:
                s_pool[11].append(2)
            elif (70.0 < x11 <= 85.0) or (35.0 < x11 <= 50.0):
                s_pool[11].append(1)
            else:
                s_pool[11].append(0)

            # 11. (#7) MSW_Ankle_Dorsiflexion (Appendix B, pag. 34 - evaluat la msw_frame)
            x7 = float(theta_ankle[msw_frame])
            if x7 > 30.0 or x7 <= -20.0:
                s_pool[7].append(2)
            elif (15.0 < x7 <= 30.0) or (-20.0 < x7 <= -5.0):
                s_pool[7].append(1)
            else:
                s_pool[7].append(0)

            # 12. (#6) MSW_Foot_Clearance (Appendix B, pag. 34 - evaluat la msw_frame)
            v_ft = float(ft[msw_frame])
            v_st = float(st_dist[msw_frame])
            v_ml = float(ml[msw_frame])
            v_fh = float(fh[msw_frame])
            v_sh = float(sh[msw_frame])

            if v_ml >= v_ft:
                s_pool[6].append(1)
            elif (v_st >= v_ft) and (v_sh >= v_fh):
                s_pool[6].append(0)
            elif (v_sh < v_fh) and (v_st < v_ft):
                s_pool[6].append(2)
            elif (v_st < v_ft) and (v_sh >= v_fh):
                s_pool[6].append(1)
            else:
                s_pool[6].append(1)

        aggregated = {p: _mode_score(vals) for p, vals in s_pool.items()}
        other_leg = "L" if target_leg == "R" else "R"
        return {
            target_leg: aggregated,
            other_leg: {},
        }

    def analyze(self):
        kpts = self._preprocess_keypoints()
        if kpts is None:
            return None

        view, direction = self.detect_view_and_direction(kpts)
        strides = self._detect_gait_events_and_strides(kpts, view, direction)

        if view == "sagittal":
            scores = self._compute_sagittal_scores(kpts, direction, strides)
        elif view == "coronal" and direction == "frontal":
            scores = self._compute_coronal_frontal_scores(kpts, strides)
        else:
            scores = self._compute_coronal_rear_scores(kpts, strides)

        return {
            "video_name": self.video_name,
            "frames": len(kpts),
            "view": view,
            "direction": direction,
            "strides_count": len(strides),
            "scores": scores,
        }


class MultiViewEVGSAnalyzer:
    """
    Combina rezultatele din cele 4 videoclipuri (dreapta.mp4, stanga.mp4, fata.mp4, spate.mp4)
    intr-un raport EVGS complet (34 parametri: 17 Left + 17 Right) conform Ramesh et al. (2023).
    """

    def __init__(self):
        self.video_results = []

    def add_video_result(self, result):
        if result is not None:
            self.video_results.append(result)

    def _aggregate_final_scores(self):
        pool = {"L": {p: [] for p in range(1, 18)},
                "R": {p: [] for p in range(1, 18)}}

        for res in self.video_results:
            for leg in ["L", "R"]:
                for p, val in res["scores"].get(leg, {}).items():
                    if val is not None:
                        pool[leg][p].append(val)

        final_L = {}
        final_R = {}
        for p in range(1, 18):
            m_l = _mode_score(pool["L"][p])
            m_r = _mode_score(pool["R"][p])
            final_L[p] = m_l if m_l is not None else "N/A"
            final_R[p] = m_r if m_r is not None else "N/A"

        total_L = sum(v for v in final_L.values() if isinstance(v, (int, float)))
        total_R = sum(v for v in final_R.values() if isinstance(v, (int, float)))

        return final_L, final_R, total_L, total_R

    @staticmethod
    def _classify_evgs_total(score, max_score=34):
        if not isinstance(score, (int, float)):
            return "N/A"
        ratio = score / float(max_score)
        if score == 0:
            return "Normal (0)"
        elif ratio <= 1.0 / 3.0:
            return f"Deviatie usoara (1 - {int(round(max_score / 3.0))})"
        elif ratio <= 2.0 / 3.0:
            return f"Deviatie moderata ({int(round(max_score / 3.0)) + 1} - {int(round(2.0 * max_score / 3.0))})"
        else:
            return f"Deviatie severa ({int(round(2.0 * max_score / 3.0)) + 1} - {max_score})"

    def export_csv(self, csv_filepath):
        if not self.video_results:
            print("[WARN] Niciun videoclip valid nu a fost analizat.")
            return None

        final_L, final_R, total_L, total_R = self._aggregate_final_scores()
        total_combined = total_L + total_R
        timestamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        evgs_legend = [
            "1. Initial Contact: 0 (Calcai >20 deg), 1 (Talpa plata 0-20 deg), 2 (Varf <0 deg)",
            "2. Heel Lift in Stance: 0 (Normal intre MSt si opp FS), 1 (Devreme/Intarziat), 2 (Fara contact calcai/varf)",
            "3. Max Ankle Dorsiflexion (Stance): 0 (5-25 df), 1 (10pl-4df / 26-40df), 2 (>40df / >10pl)",
            "4. Hindfoot Varus/Valgus: 0 (0-5 valgus), 1 (6-15 valgus / 1-10 varus), 2 (>15 valgus / >10 varus)",
            "5. Foot Rotation in Stance: 0 (0-20 ext), 1 (21-40 ext / 1-25 int), 2 (>40 ext / >25 int)",
            "6. Foot Clearance in Swing: 0 (Complet), 1 (Redus / Pasi inalti), 2 (Zero garda la sol)",
            "7. Max Ankle Dorsiflexion (Swing): 0 (15df-5pl), 1 (16-30df / 6-20pl), 2 (>30df / >20pl)",
            "8. Knee Progression Angle: 0 (Neutru -25..25), 1 (Rotatie <-25 sau >25)",
            "9. Peak Knee Extension (Stance): 0 (0-15 flex), 1 (16-25 flex / 1-10 ext), 2 (>25 flex / >10 ext)",
            "10. Knee Position (Terminal Swing): 0 (5-15 flex), 1 (16-30 flex / 4 flex-10 ext), 2 (>30 flex / >10 ext)",
            "11. Peak Knee Flexion in Swing: 0 (50-70 flex), 1 (35-50 / 70-85 flex), 2 (<=35 / >85 flex)",
            "12. Peak Hip Extension (Stance): 0 (0-20 ext), 1 (1-15 flex / 21-35 ext), 2 (>15 flex / >35 ext)",
            "13. Peak Hip Flexion (Swing): 0 (25-45 flex), 1 (10-25 / 45-60 flex), 2 (<=10 / >60 flex)",
            "14. Pelvic Obliquity: 0 (-1..6 deg), 1 (-10..-1 / 6..15 deg), 2 (<-10 / >15 deg)",
            "15. Pelvic Rotation: 0 (-6..11 deg), 1 (-15..-6 / 11..21 deg), 2 (<-15 / >21 deg)",
            "16. Peak Sagittal Trunk: 0 (-5..5 deg), 1 (<-5 / 5..15 deg), 2 (>15 deg)",
            "17. Max Trunk Lateral Shift: 0 (0-5 deg), 1 (<0 / 6-15 deg), 2 (>15 deg)"
        ]

        rows = []
        rows.append(["=== MULTI-VIEW AUTOMATED EVGS REPORT (Ramesh et al. 2023) ===", "", "", "", "", "", "--- LEGENDA PRAGURI CLINICE EVGS ---"])
        rows.append(["Generated Timestamp", timestamp])
        rows.append([])

        rows.append(["=== INPUT VIDEOS PROCESSED ===", "Detected Plane", "Detected Direction", "Frames", "Strides Detected"])
        for res in self.video_results:
            rows.append([res["video_name"], res["view"], res["direction"], res["frames"], res["strides_count"]])
        rows.append([])

        rows.append(["=== EDINBURGH VISUAL GAIT SCORE (EVGS) ===", "Left (L)", "Right (R)", "Optimal Plane & Event", "", "", "=== SCALARE PARAMETRI EVGS ==="])
        for idx, name in enumerate(EVGS_PARAM_NAMES, start=1):
            rows.append([
                name,
                final_L[idx],
                final_R[idx],
                PARAM_VIEW_SOURCE[idx],
                "",
                "",
                evgs_legend[idx - 1]
            ])

        rows.append([])
        rows.append([
            "TOTAL EVGS SCORE PER LEG (Interval: 0 - 34)",
            total_L,
            total_R,
            f"L: {self._classify_evgs_total(total_L, 34)} | R: {self._classify_evgs_total(total_R, 34)}",
            "",
            "",
            "--- INTERVALE FINALE EVGS (PER PICIOR: 0 - 34) ---"
        ])
        rows.append([
            "COMBINED EVGS SCORE L+R (Interval: 0 - 68)",
            total_combined,
            "",
            self._classify_evgs_total(total_combined, 68),
            "",
            "",
            "0 = Normal | 1-11 = Usoara | 12-22 = Moderata | 23-34 = Severa"
        ])
        rows.append([
            "",
            "",
            "",
            "",
            "",
            "",
            "--- INTERVALE COMBINATE L+R (0 - 68): 0 = Normal | 1-22 = Usoara | 23-45 = Moderata | 46-68 = Severa ---"
        ])

        with open(csv_filepath, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        print(f"[INFO] Raport Multi-View EVGS exportat cu succes in: {csv_filepath}")
        return csv_filepath