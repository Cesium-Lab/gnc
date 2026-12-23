"""Decoding TLEs"""

from dataclasses import dataclass
import numpy as np

from ..constants import DEG_TO_RAD
from ..math.time import greg_to_jd
from ..world.constants import MU_EARTH
from .coes import COES, ta_from_M


def parse_tle(line1: str, line2: str, mu = MU_EARTH):
    """https://celestrak.org/NORAD/documentation/spacetrk.pdf"""
    if len(line1) != 69 or len(line2) != 69:
        raise ValueError(f"Line 1 or 2 not 69 characters ({len(line1)}, {len(line2)})")
    
    sat_num = int(line1[2:7])
    classification = line1[7]

    # I guess I'll round
    def to_year(y):
        return 1900 + y if y >= 50 else 2000 + y

    def chk(line: str):
        return sum([int(i) for i in line if i.isnumeric()]) % 10
    
    # launch_yr = to_year(int(line1[9:11]))

    # launch_num = int(line1[11:14])
    # piece_of_launch = int(line1[14])

    intl_designator = line1[9:17]

    epoch_yr = to_year(int(line1[18:19]))
    day_frac = float(line1[20:32])
    epoch_jd = greg_to_jd(epoch_yr, 1, 1, 0, 0, 0) + day_frac

    n_dot = float(line1[33:43])  # rev/day2
    n_ddot = float(line1[44:52])  # rev/day3
    B_star = (float(line1[53:60]) / 1e5)**(int(line1[59:61]))  # 1/R_E

    ephem_type = line1[62]
    chk1 = int(line1[68])
    if chk1 != chk(line1):
        raise ValueError(f"TLE checksum 1 received {chk1} expected {chk(line1)}")

    i_deg = float(line2[8:16])
    raan_deg = float(line2[17:25])
    ecc = float(line2[26:33]) / 1e7
    aop_deg = float(line2[34:42])
    M_deg = float(line2[43:51])
    n_deg = float(line2[52:63])

    rev_num = int(line2[63:68])
    
    chk2 = int(line2[68])
    if chk2 != chk(line2):
        raise ValueError(f"TLE checksum 2 received {chk2} expected {chk(line2)}")

    a = np.cbrt(mu/(n_deg*DEG_TO_RAD)**2)  # m
    coes = COES(a=a, e=ecc, i=i_deg*DEG_TO_RAD, raan=raan_deg*DEG_TO_RAD,
                aop=aop_deg*DEG_TO_RAD, ta=ta_from_M(M_deg))


    

    




    







# TODO: TEME