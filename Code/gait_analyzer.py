import os
import csv
import numpy as np
import datetime as dt
from collections import Counter
from scipy.signal import butter, filtfilt, find_peaks
from scipy.interpolate import interp1d
import config


MP = {
    "nose": 0,
    "l_shoulder": 11, "r_shoulder": 12,
    "l_hip": 23, "r_hip": 24,
    "l_knee": 25, "r_knee": 26,
    "l_ankle": 27, "r_ankle": 28,
    "l_heel": 29, "r_heel": 30,
    "l_toe": 31, "r_toe": 32,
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
    3: "Sagittal (TSt)",
    4: "Coronal Rear (MSt)",
    5: "Coronal Frontal (MSt)",
    6: "Sagittal (MSw)",
    7: "Sagittal (MSw)",
    8: "Coronal Frontal (MSt)",
    9: "Sagittal (TSt)",
    10: "Sagittal (TSw/IC)",
    11: "Sagittal (MSw)",
    12: "Sagittal (TSt)",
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
    # Daca exista egalitate, alegem scorul mai mare pentru a nu subestima patologia
    return candidates[-1]


def _wrap_deg(angle_deg):
    """Normalizeaza un unghi in intervalul [-180, 180]."""
    return (angle_deg + 180.0) % 360.0 - 180.0


def _vec_angle_from_vertical_deg(p_top, p_bottom):
    """
    Unghiul segmentului (p_bottom -> p_top) fata de verticala in sus [0, -1] (in coordonate imagine Y in jos).
    0 deg = perfect vertical.
    Pozitiv = inclinat spre dreapta (dx > 0), Negativ = inclinat spre stanga (dx < 0).
    """
    dx = p_top[:, 0] - p_bottom[:, 0]
    dy = p_bottom[:, 1] - p_top[:, 1]  # pozitiv cand p_top este deasupra lui p_bottom
    return np.degrees(np.arctan2(dx, np.where(np.abs(dy) < 1e-6, 1e-6, dy)))


class SingleVideoProcessor:
    """Proceseaza un singur videoclip .mp4 conform formulelor exacte din Ramesh et al. (Sensors 2023)."""

    def __init__(self, video_name, fps=30.0, frame_height=1080):
        self.video_name = video_name
        self.fps = fps if fps > 1.0 else 30.0
        self.frame_height = frame_height
        self.raw_frames = []

    def add_frame(self, kpts_33):
        if kpts_33 is not None:
            self.raw_frames.append(kpts_33.copy())

    def _preprocess_keypoints(self):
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
                if np.sum(valid_mask) >= 4:
                    f_interp = interp1d(
                        frames_idx[valid_mask],
                        series[valid_mask],
                        kind="cubic",
                        bounds_error=False,
                        fill_value=(series[valid_mask][0], series[valid_mask][-1]),
                    )
                    series = f_interp(frames_idx)
                elif np.sum(valid_mask) >= 1:
                    series = np.interp(frames_idx, frames_idx[valid_mask], series[valid_mask])

                nyquist = 0.5 * self.fps
                cutoff = min(config.BUTTERWORTH_CUTOFF_HZ, nyquist * 0.8)
                if n_frames > 15 and cutoff > 1.0:
                    b, a = butter(config.BUTTERWORTH_ORDER, cutoff / nyquist, btype="low")
                    series = filtfilt(b, a, series)

                data[:, kp, coord] = series

        return data[:, :, :2]

    def detect_view_and_direction(self, kpts):
        mid_shoulder = (kpts[:, MP["l_shoulder"]] + kpts[:, MP["r_shoulder"]]) / 2.0
        mid_hip = (kpts[:, MP["l_hip"]] + kpts[:, MP["r_hip"]]) / 2.0
        trunk_len = np.linalg.norm(mid_shoulder - mid_hip, axis=1)

        k = max(3, min(5, len(trunk_len) // 4))
        start_trunk = np.mean(trunk_len[:k])
        end_trunk = np.mean(trunk_len[-k:])
        abs_trunk_diff = abs(start_trunk - end_trunk)

        sagittal_thresh = config.SAGITTAL_TRUNK_DIFF_RATIO * self.frame_height

        nose_x = kpts[:, MP["nose"], 0]
        start_x = np.mean(nose_x[:k])
        end_x = np.mean(nose_x[-k:])
        x_travel = abs(end_x - start_x)

        if abs_trunk_diff < sagittal_thresh and x_travel > (0.12 * self.frame_height):
            view = "sagittal"
            direction = "left-to-right" if (start_x - end_x) < 0 else "right-to-left"
        else:
            view = "coronal"
            direction = "frontal" if (start_trunk - end_trunk) < 0 else "rear"

        return view, direction

    def _detect_gait_events_and_strides(self, kpts, view, direction):
        n = len(kpts)
        mid_hip = (kpts[:, MP["l_hip"]] + kpts[:, MP["r_hip"]]) / 2.0
        min_peak_dist = max(int(0.35 * self.fps), 5)

        if view == "sagittal":
            sign = 1.0 if direction == "left-to-right" else -1.0
            l_heel_rel_x = sign * (kpts[:, MP["l_heel"], 0] - mid_hip[:, 0])
            r_heel_rel_x = sign * (kpts[:, MP["r_heel"], 0] - mid_hip[:, 0])
            l_toe_rel_x = sign * (kpts[:, MP["l_toe"], 0] - mid_hip[:, 0])
            r_toe_rel_x = sign * (kpts[:, MP["r_toe"], 0] - mid_hip[:, 0])

            l_fs, _ = find_peaks(l_heel_rel_x, distance=min_peak_dist, prominence=8)
            r_fs, _ = find_peaks(r_heel_rel_x, distance=min_peak_dist, prominence=8)
            l_fo, _ = find_peaks(-l_toe_rel_x, distance=min_peak_dist, prominence=8)
            r_fo, _ = find_peaks(-r_toe_rel_x, distance=min_peak_dist, prominence=8)
        else:
            l_heel_y = kpts[:, MP["l_heel"], 1]
            r_heel_y = kpts[:, MP["r_heel"], 1]
            l_toe_y = kpts[:, MP["l_toe"], 1]
            r_toe_y = kpts[:, MP["r_toe"], 1]

            l_fs, _ = find_peaks(l_heel_y, distance=min_peak_dist, prominence=4)
            r_fs, _ = find_peaks(r_heel_y, distance=min_peak_dist, prominence=4)
            l_fo, _ = find_peaks(-l_toe_y, distance=min_peak_dist, prominence=4)
            r_fo, _ = find_peaks(-r_toe_y, distance=min_peak_dist, prominence=4)

        toe_dist = np.linalg.norm(kpts[:, MP["l_toe"]] - kpts[:, MP["r_toe"]], axis=1)
        crossings, _ = find_peaks(-toe_dist, distance=max(int(0.25 * self.fps), 4))

        strides = []

        def build_leg_strides(fs_arr, opp_fs_arr, fo_arr, opp_fo_arr, leg_tag):
            for i in range(len(fs_arr) - 1):
                s_start = int(fs_arr[i])
                s_end = int(fs_arr[i + 1])
                if s_end - s_start < 8:
                    continue

                opp_fs_in = opp_fs_arr[(opp_fs_arr > s_start) & (opp_fs_arr < s_end)]
                fo_in = fo_arr[(fo_arr > s_start) & (fo_arr < s_end)]
                opp_fo_in = opp_fo_arr[(opp_fo_arr > s_start) & (opp_fo_arr < s_end)]
                cross_in = crossings[(crossings > s_start) & (crossings < s_end)]

                fo_frame = int(fo_in[0]) if len(fo_in) > 0 else int(s_start + 0.60 * (s_end - s_start))
                opp_fs_frame = int(opp_fs_in[0]) if len(opp_fs_in) > 0 else int(s_start + 0.50 * (s_end - s_start))
                opp_fo_frame = int(opp_fo_in[0]) if len(opp_fo_in) > 0 else int(s_start + 0.12 * (s_end - s_start))

                mst_candidates = cross_in[cross_in < fo_frame]
                mst_frame = int(mst_candidates[0]) if len(mst_candidates) > 0 else int((s_start + fo_frame) // 2)

                msw_candidates = cross_in[cross_in > fo_frame]
                msw_frame = int(msw_candidates[0]) if len(msw_candidates) > 0 else int((fo_frame + s_end) // 2)

                tst_frame = max(s_start, min(n - 1, opp_fs_frame))
                tsw_frame = max(s_start, min(n - 1, s_end - 1))

                strides.append({
                    "leg": leg_tag,
                    "ic": s_start,
                    "mst": mst_frame,
                    "tst": tst_frame,
                    "fo": fo_frame,
                    "msw": msw_frame,
                    "tsw": tsw_frame,
                    "end": s_end,
                    "opp_fs": opp_fs_frame,
                    "opp_fo": opp_fo_frame,
                })

        build_leg_strides(l_fs, r_fs, l_fo, r_fo, "L")
        build_leg_strides(r_fs, l_fs, r_fo, l_fo, "R")

        if len(strides) == 0 and n >= 20:
            for leg_tag in ["L", "R"]:
                strides.append({
                    "leg": leg_tag,
                    "ic": 0,
                    "mst": int(0.30 * n),
                    "tst": int(0.50 * n),
                    "fo": int(0.60 * n),
                    "msw": int(0.80 * n),
                    "tsw": n - 1,
                    "end": n - 1,
                    "opp_fs": int(0.50 * n),
                    "opp_fo": int(0.12 * n),
                })

        return strides

    def _compute_sagittal_scores(self, kpts, direction, strides):
        """
        Calculeaza cei 12 parametri EVGS din planul sagital conform formulelor exacte din PDF (Ec. 2-9 & Appendix B):
        - In left-to-right, piciorul dinspre camera (neocluzionat) este R.
        - In right-to-left, piciorul dinspre camera (neocluzionat) este L.
        """
        forward_sign = 1.0 if direction == "left-to-right" else -1.0
        mid_shoulder = (kpts[:, MP["l_shoulder"]] + kpts[:, MP["r_shoulder"]]) / 2.0
        mid_hip = (kpts[:, MP["l_hip"]] + kpts[:, MP["r_hip"]]) / 2.0

        # #16 Trunk sagittal angle: pozitiv = aplecat inainte (forward), negativ = pe spate (backward)
        trunk_sag = forward_sign * _vec_angle_from_vertical_deg(mid_shoulder, mid_hip)

        # #15 Pelvic rotation surrogate (Appendix B, pag. 33)
        if direction == "left-to-right":
            pelv_vec = kpts[:, MP["r_hip"]] - kpts[:, MP["l_hip"]]
        else:
            pelv_vec = kpts[:, MP["l_hip"]] - kpts[:, MP["r_hip"]]
        pelvis_rot = np.degrees(np.arctan2(pelv_vec[:, 1], pelv_vec[:, 0]) - np.pi / 2.0)
        pelvis_rot = _wrap_deg(pelvis_rot)

        leg_scores = {"L": {p: [] for p in [1, 2, 3, 6, 7, 9, 10, 11, 12, 13, 15, 16]},
                      "R": {p: [] for p in [1, 2, 3, 6, 7, 9, 10, 11, 12, 13, 15, 16]}}

        # Evaluam prioritar piciorul dinspre camera (neocluzionat), dar pastram si celalalt ca fallback
        preferred_leg = "R" if direction == "left-to-right" else "L"
        selected_strides = [s for s in strides if s["leg"] == preferred_leg]
        if not selected_strides:
            selected_strides = strides

        for st in selected_strides:
            leg = st["leg"]
            opp = "R" if leg == "L" else "L"

            hip = kpts[:, MP["l_hip" if leg == "L" else "r_hip"]]
            knee = kpts[:, MP["l_knee" if leg == "L" else "r_knee"]]
            ankle = kpts[:, MP["l_ankle" if leg == "L" else "r_ankle"]]
            heel = kpts[:, MP["l_heel" if leg == "L" else "r_heel"]]
            toe = kpts[:, MP["l_toe" if leg == "L" else "r_toe"]]

            opp_knee = kpts[:, MP["l_knee" if opp == "L" else "r_knee"]]
            opp_heel = kpts[:, MP["l_heel" if opp == "L" else "r_heel"]]
            opp_toe = kpts[:, MP["l_toe" if opp == "L" else "r_toe"]]

            # 1. Unghiul trunchiului si al coapsei fata de verticala
            trunk_vert = forward_sign * _vec_angle_from_vertical_deg(mid_shoulder, mid_hip)
            thigh_vert = forward_sign * _vec_angle_from_vertical_deg(hip, knee)
            # Hip angle (Ec. 2-5): pozitiv = flexie (coapsa in fata trunchiului), negativ = extensie
            hip_angle = thigh_vert - trunk_vert

            # 2. Unghiul gambei (shank) fata de verticala: pozitiv = genunchiul in fata gleznei
            shank_vert = forward_sign * _vec_angle_from_vertical_deg(knee, ankle)
            # Knee flexion angle (Ec. 6-7): pozitiv = flexie, negativ = hiperextensie
            knee_angle = thigh_vert - shank_vert

            # 3. Unghiul talpii (heel -> toe) fata de directia orizontala de mers:
            # In imagine Y creste in jos, deci varf ridicat -> toe_y < heel_y -> foot_pitch > 0
            dx_foot = forward_sign * (toe[:, 0] - heel[:, 0])
            dy_foot = heel[:, 1] - toe[:, 1]  # pozitiv cand varful este mai sus decat calcaiul
            foot_pitch = np.degrees(np.arctan2(dy_foot, np.where(np.abs(dx_foot) < 1e-6, 1e-6, dx_foot)))

            # 4. Unghiul gleznei (Ec. 8-9, Fig. 9): dorsiflexie pozitiva, plantiflexie negativa
            # Cand talpa este orizontala (foot_pitch = 0) si gamba verticala (shank_vert = 0), glezna = 0 deg
            ankle_df = shank_vert + foot_pitch

            ic, mst, tst, fo, msw, end = st["ic"], st["mst"], st["tst"], st["fo"], st["msw"], st["end"]
            stance_slice = slice(ic, max(ic + 1, fo + 1))
            swing_slice = slice(fo, max(fo + 1, end + 1))

            # #1 Initial Contact (la IC, cautam intr-o fereastra mica +/- 2 cadre pentru robustete)
            w_ic = slice(max(0, ic - 2), min(len(kpts), ic + 3))
            fa_ic = np.max(foot_pitch[w_ic])
            s1 = 0 if fa_ic > 20.0 else (1 if fa_ic >= 0.0 else 2)
            leg_scores[leg][1].append(s1)

            # #10 Knee extension in terminal swing (in jurul IC / TSw)
            kx_ic = np.min(knee_angle[w_ic])
            s10 = 0 if (5.0 <= kx_ic <= 15.0) else (1 if (15.0 < kx_ic <= 25.0 or -10.0 <= kx_ic < 5.0) else 2)
            leg_scores[leg][10].append(s10)

            # #13 Peak hip flexion in swing (maximul flexiei soldului pe faza de swing / IC)
            w_swing_hip = slice(max(0, msw), min(len(kpts), end + 2))
            hf_peak = np.max(hip_angle[w_swing_hip])
            s13 = 0 if (25.0 <= hf_peak <= 45.0) else (1 if (10.0 <= hf_peak < 25.0 or 45.0 < hf_peak <= 60.0) else 2)
            leg_scores[leg][13].append(s13)

            # #16 Peak sagittal trunk position in stance (maximul deviatiei pe stance)
            tr_stance = trunk_sag[stance_slice]
            tr_peak = tr_stance[np.argmax(np.abs(tr_stance))]
            s16 = 0 if (-5.0 <= tr_peak <= 5.0) else (1 if (tr_peak < -5.0 or 5.0 < tr_peak <= 15.0) else 2)
            leg_scores[leg][16].append(s16)

            # #15 Pelvic rotation in midstance (la MSt)
            pr_mst = pelvis_rot[mst]
            s15 = 0 if (-5.0 <= pr_mst <= 10.0) else (1 if (-15.0 <= pr_mst < -5.0 or 10.0 < pr_mst <= 20.0) else 2)
            leg_scores[leg][15].append(s15)

            # #2 Heel lift in stance (Appendix B, pag. 33)
            fa_mst = foot_pitch[mst]
            if -10.0 <= fa_mst <= 10.0:
                s2 = 0 if (mst < fo < st["opp_fs"]) else 1
            else:
                s2 = 2
            leg_scores[leg][2].append(s2)

            # #12 Peak hip extension in stance (minimul = extensia maxima pe stance)
            he_peak = np.min(hip_angle[stance_slice])
            s12 = 0 if (-20.0 <= he_peak <= 0.0) else (1 if (-35.0 <= he_peak < -20.0 or 0.0 < he_peak <= 15.0) else 2)
            leg_scores[leg][12].append(s12)

            # #9 Peak knee extension in stance (extensia maxima = valoarea minima a flexiei pe stance)
            ke_peak = np.min(knee_angle[stance_slice])
            s9 = 0 if (0.0 <= ke_peak <= 15.0) else (1 if (15.0 < ke_peak <= 30.0 or -10.0 <= ke_peak < 0.0) else 2)
            leg_scores[leg][9].append(s9)

            # #3 Max ankle dorsiflexion in stance (maximul pe stance)
            ad_stance_max = np.max(ankle_df[stance_slice])
            s3 = 0 if (5.0 <= ad_stance_max <= 25.0) else (1 if (-10.0 <= ad_stance_max < 5.0 or 25.0 < ad_stance_max <= 40.0) else 2)
            leg_scores[leg][3].append(s3)

            # #11 Peak knee flexion in swing (maximul pe swing)
            kf_swing_max = np.max(knee_angle[swing_slice])
            s11 = 0 if (50.0 <= kf_swing_max <= 70.0) else (1 if (35.0 <= kf_swing_max < 50.0 or 70.0 < kf_swing_max <= 85.0) else 2)
            leg_scores[leg][11].append(s11)

            # #7 Max ankle dorsiflexion in swing (maximul pe swing)
            ad_swing_max = np.max(ankle_df[swing_slice])
            s7 = 0 if (-5.0 <= ad_swing_max <= 15.0) else (1 if (-20.0 <= ad_swing_max < -5.0 or 15.0 < ad_swing_max <= 30.0) else 2)
            leg_scores[leg][7].append(s7)

            # #6 Foot clearance in swing (la MSw)
            swing_toe_y = toe[msw, 1]
            stance_toe_y = opp_toe[msw, 1]
            swing_heel_y = heel[msw, 1]
            stance_heel_y = opp_heel[msw, 1]
            mid_shank_y = 0.5 * (opp_knee[msw, 1] + stance_heel_y)

            if swing_toe_y <= mid_shank_y:
                s6 = 1  # High step
            elif swing_toe_y < stance_toe_y and swing_heel_y < stance_heel_y:
                s6 = 0  # Full clearance
            elif swing_heel_y < stance_heel_y and swing_toe_y >= stance_toe_y:
                s6 = 1  # Reduced clearance
            else:
                s6 = 2  # No clearance
            leg_scores[leg][6].append(s6)

        return {
            "L": {p: _mode_score(vals) for p, vals in leg_scores["L"].items()},
            "R": {p: _mode_score(vals) for p, vals in leg_scores["R"].items()},
        }

    def _compute_coronal_frontal_scores(self, kpts, strides):
        """
        Planul Coronal Frontal (Appendix B, Sectiunea A, pag. 30-31):
        #5 Foot rotation, #8 Knee progression angle, #14 Pelvic obliquity, #17 Lateral trunk shift.
        """
        mid_shoulder = (kpts[:, MP["l_shoulder"]] + kpts[:, MP["r_shoulder"]]) / 2.0
        mid_hip = (kpts[:, MP["l_hip"]] + kpts[:, MP["r_hip"]]) / 2.0

        # #17 Lateral trunk shift (unghiul trunchiului fata de verticala)
        trunk_lat = _vec_angle_from_vertical_deg(mid_shoulder, mid_hip)

        # #14 Pelvic obliquity (unghiul liniei dintre solduri fata de orizontala)
        dx_hip = kpts[:, MP["l_hip"], 0] - kpts[:, MP["r_hip"], 0]
        dy_hip = kpts[:, MP["r_hip"], 1] - kpts[:, MP["l_hip"], 1]  # pozitiv cand soldul stang e mai sus
        pelvic_obl = np.degrees(np.arctan2(dy_hip, np.where(np.abs(dx_hip) < 1e-6, 1e-6, dx_hip)))

        leg_scores = {"L": {p: [] for p in [5, 8, 14, 17]},
                      "R": {p: [] for p in [5, 8, 14, 17]}}

        for st in strides:
            leg = st["leg"]
            ic, mst, fo = st["ic"], st["mst"], st["fo"]
            stance_slice = slice(ic, max(ic + 1, fo + 1))

            knee = kpts[:, MP["l_knee" if leg == "L" else "r_knee"]]
            ankle = kpts[:, MP["l_ankle" if leg == "L" else "r_ankle"]]
            heel = kpts[:, MP["l_heel" if leg == "L" else "r_heel"]]
            toe = kpts[:, MP["l_toe" if leg == "L" else "r_toe"]]

            # Proiectia axei talpii (heel -> toe) fata de verticala in jos [0, +1] in plan frontal
            dx_foot = toe[:, 0] - heel[:, 0]
            dy_foot = toe[:, 1] - heel[:, 1]
            foot_frontal_ang = np.degrees(np.arctan2(dx_foot, np.where(np.abs(dy_foot) < 1e-6, 1e-6, dy_foot)))
            # Pentru piciorul stang (L): rotatie externa = varful spre dreapta imaginii (dx > 0 -> unghi pozitiv)
            # Pentru piciorul drept (R): rotatie externa = varful spre stanga imaginii (dx < 0 -> unghi negativ)
            ext_rot = foot_frontal_ang[mst] if leg == "L" else -foot_frontal_ang[mst]

            # #5 Foot rotation in stance: 0 (0..20 ext), 1 (21..40 ext sau 1..25 int), 2 (>40 ext sau >25 int)
            s5 = 0 if (-5.0 <= ext_rot <= 20.0) else (1 if (-25.0 <= ext_rot < -5.0 or 20.0 < ext_rot <= 40.0) else 2)
            leg_scores[leg][5].append(s5)

            # #8 Knee progression angle: deviatia laterala a genunchiului fata de linia sold-glezna + rotatie
            dx_knee = knee[mst, 0] - ankle[mst, 0]
            dy_knee = ankle[mst, 1] - knee[mst, 1]
            shank_frontal = np.degrees(np.arctan2(dx_knee, max(abs(dy_knee), 1e-6)))
            knee_prog = shank_frontal if leg == "L" else -shank_frontal
            s8 = 0 if (-10.0 <= knee_prog <= 15.0 and -25.0 <= ext_rot <= 25.0) else (
                1 if (-25.0 <= knee_prog <= 30.0) else 2)
            leg_scores[leg][8].append(s8)

            # #14 Pelvic obliquity at mid-stance (maximul pe stance)
            po_stance = pelvic_obl[stance_slice] if leg == "L" else -pelvic_obl[stance_slice]
            po_peak = po_stance[np.argmax(np.abs(po_stance))]
            s14 = 0 if (-1.0 <= po_peak <= 5.0) else (1 if (-10.0 <= po_peak < -1.0 or 5.0 < po_peak <= 15.0) else 2)
            leg_scores[leg][14].append(s14)

            # #17 Maximum lateral trunk shift in stance
            tl_max = np.max(np.abs(trunk_lat[stance_slice]))
            s17 = 0 if tl_max <= 5.0 else (1 if tl_max <= 15.0 else 2)
            leg_scores[leg][17].append(s17)

        return {
            "L": {p: _mode_score(vals) for p, vals in leg_scores["L"].items()},
            "R": {p: _mode_score(vals) for p, vals in leg_scores["R"].items()},
        }

    def _compute_coronal_rear_scores(self, kpts, strides):
        """
        Planul Coronal Rear (Appendix B, Sectiunea B, pag. 31-32):
        #4 Hindfoot valgus/varus (unghiul glezna-calcai fata de verticala).
        """
        leg_scores = {"L": {4: []}, "R": {4: []}}

        for st in strides:
            leg = st["leg"]
            mst = st["mst"]

            ankle = kpts[:, MP["l_ankle" if leg == "L" else "r_ankle"]]
            heel = kpts[:, MP["l_heel" if leg == "L" else "r_heel"]]

            hindfoot_ang = _vec_angle_from_vertical_deg(ankle, heel)
            # Din spate (rear): L este pe stanga imaginii, R pe dreapta.
            # Valgus = calcaiul fuge spre exterior (dx_heel spre exterior -> ankle mai spre interior).
            hf = -hindfoot_ang[mst] if leg == "L" else hindfoot_ang[mst]

            # 0: 0..5 deg valgus (si pana la 0 varus); 1: 6..15 valgus sau 1..10 varus; 2: >15 valgus sau >10 varus
            s4 = 0 if (0.0 <= hf <= 5.0) else (1 if (-10.0 <= hf < 0.0 or 5.0 < hf <= 15.0) else 2)
            leg_scores[leg][4].append(s4)

        return {
            "L": {4: _mode_score(leg_scores["L"][4])},
            "R": {4: _mode_score(leg_scores["R"][4])},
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
    intr-un raport EVGS complet (34 parametri: 17 Left + 17 Right).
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
            "8. Knee Progression Angle: 0 (Neutru), 1 (Rotatie moderata), 2 (Rotula partial ascunsa)",
            "9. Peak Knee Extension (Stance): 0 (0-15 flex), 1 (16-30 flex / 1-10 ext), 2 (>30 flex / >10 ext)",
            "10. Knee Position (Terminal Swing): 0 (5-15 flex), 1 (16-25 flex / 4 flex-10 ext), 2 (>25 flex / >10 ext)",
            "11. Peak Knee Flexion in Swing: 0 (50-70 flex), 1 (35-49 / 71-85 flex), 2 (<35 / >85 flex)",
            "12. Peak Hip Extension (Stance): 0 (0-20 ext), 1 (1-15 flex / 21-35 ext), 2 (>15 flex / >35 ext)",
            "13. Peak Hip Flexion (Swing): 0 (25-45 flex), 1 (10-24 / 46-60 flex), 2 (<10 / >60 flex)",
            "14. Pelvic Obliquity: 0 (0-5 sus), 1 (6-15 sus / 1-10 jos), 2 (>15 sus / >10 jos)",
            "15. Pelvic Rotation: 0 (5 retr-10 pro), 1 (6-15 retr / 11-20 pro), 2 (>15 retr / >20 pro)",
            "16. Peak Sagittal Trunk: 0 (0-5 fwd/back), 1 (6-15 fwd / >5 back), 2 (>15 fwd)",
            "17. Max Trunk Lateral Shift: 0 (0-5 deg), 1 (6-15 deg), 2 (>15 deg)"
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