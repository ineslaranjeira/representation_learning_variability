"""Download the session-1 left-camera video, camera times, wheel and trials for the PC2-extreme example mice
(representation_learning/wheel_segmentation/video_clips/). Serial (Alyx rate limits). python fetch.py [mouse ...]"""
import sys
import time
from one.api import ONE

SESSIONS = {   # first training session; PC2 = session-1 score on the vigor axis of 4_session_wheel_pca
    'DY_007': '4c69dc31-872b-479b-b274-2ab5200750ac', 'ZFM-01934': 'c0bd2e02-c276-4bc0-9a2d-1ec5ae422e6d',
    'CSH_ZAD_002': '16d65a8b-e725-4bff-b2e1-34cbf8deb42e',                                   # low PC2
    'NYU-27': 'a1e23613-69d2-4a77-b62b-2bbd8c10cb77', 'NR_0023': '579b9eed-f2d1-46de-a73a-6a9e555573ad',
    'UCLA045': 'cf73c302-2877-4475-abd1-8aa54cf3db57',                                       # high PC2
    'ibl_witten_14': '6affae13-e348-4419-9284-7b159ff68b71', 'SWC_062': 'f17675c6-e969-42d2-bf44-2cc2036ca629',  # backups
    # accuracy-matched set (day-1 fraction correct .36-.48, cohort median .45)
    'DY_001': 'ce72efd3-444a-45ea-b591-3deb86a4e7be', 'PL009': '76300811-e422-497b-a3d7-380ea0564357',
    'NYU-13': 'de51b4a2-56f4-4925-b466-245d5170f039',
    # more candidates, screened with align_check.py (session-wide camera-clock check)
    'CSHL053': '85da07f3-b1d4-439d-858d-5e0329a90b6f',   # PC2 -7.3, Q3
    'ibl_witten_13': 'f6d201cf-cfef-48dc-a0ab-cc9aa502ba8d',   # PC2 -7.1, Q2
    'DY_013': '80ad825a-4884-409d-bda4-34396268145e',   # PC2 -6.9, Q2
    'DY_019': 'fe419d1a-aa2b-4aa0-ac56-a2cb0f2045c9',   # PC2 -6.2, Q1
    'SWC_013': '3673cd1c-75fe-45b1-9844-9f76fdb656ed',   # PC2 +7.9, Q3
    'CSHL059': '448e1454-01d6-4e51-ac45-9406d758a308',   # PC2 +7.8, Q3
    'UCLA043': '3f50d33d-b2cc-46aa-b7e7-2b46e2837982',   # PC2 +5.4, Q2
    'NR_0030': '07c66b18-615c-4452-980e-d8fd294def63',   # PC2 +4.7, Q3
    'KS085': '7a5a369f-e17c-41b3-84c4-8b3dfb905023',   # PC2 +5.2, Q3
    # high-PC2 candidates, round 2 (more learning-speed groups)
    'SWC_061': 'b892a97c-fee4-4e79-9285-6cdc39b53530',   # PC2 +4.0, Q2
    'NYU-21': 'c3251068-9385-4490-ba69-25cd5f622e07',   # PC2 +3.8, Q2
    'PL028': 'b2aafac3-e990-4d21-9c04-f88a173d0f67',   # PC2 +3.7, Q2
    'NYU-54': 'cce8516d-1e8e-4157-a3f9-f49c5fc402c6',   # PC2 +3.5, Q1
    'ZM_1087': '9c8e59c4-8476-4960-a764-f7cd9c554c33',   # PC2 +3.3, Q1
    'ibl_witten_03': '0604e90f-562d-459f-9c53-7a94a865fa0f',   # PC2 +3.3, Q1
    'CSHL058': '5d217d3f-0540-40b1-ad01-9b819ca3f504',   # PC2 +3.2, Q2
    'KS086': '3d1ba313-6c48-471c-b61c-6845600332b5',   # PC2 +4.2, Q5
    'PL047': '79ba497e-bfc3-496d-b9a4-b023ed762b58',   # PC2 +3.8, Q5
    'CSHL_002': '8359b36d-e771-4fca-be89-54634ab3f6c5',   # PC2 +3.9, Q4
    'SWC_052': 'fa2dc2f9-4820-42db-9ee4-f3c55825c1f7',   # PC2 +3.7, Q5
    'ZFM-05923': '00c665a3-1b37-431c-be3e-d0f9036975bb',   # PC2 +4.7, Q5
    'NR_0012': '4bbb58b0-09db-477a-ad69-548579bc43fe',   # PC2 +4.5, Q3
    'NYU-23': '1c258129-f19e-4cac-8759-f784c9398838',   # PC2 +4.3, Q4
}


def fetch(one, eid):
    for k in range(6):
        try:
            one.load_dataset(eid, '_iblrig_leftCamera.raw.mp4', collection='raw_video_data', download_only=True)
            one.load_dataset(eid, '_ibl_leftCamera.times.npy', collection='alf')
            one.load_object(eid, 'wheel', collection='alf')
            one.load_object(eid, 'trials', collection='alf')
            return 'ok'
        except Exception as e:                       # 429 / transient
            if k == 5:
                return f'{type(e).__name__}: {e}'
            time.sleep(10 * (k + 1))


if __name__ == '__main__':
    one = ONE(base_url='https://alyx.internationalbrainlab.org')
    for m in (sys.argv[1:] or list(SESSIONS)[:6]):
        t = time.time()
        print(m, fetch(one, SESSIONS[m]), f'{time.time() - t:.0f} s', flush=True)
