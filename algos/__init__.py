# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved

from utils import get_module

from .adjoint_matching import AdjointMatchingSampler
from .ahvp import AHVP
from .ahvp_stage1 import AHVPStage1
from .deft import DEFTSampler
from .shvp import SHVP
from .continuous.ode.cpgdm import ConjugatePGDMSampler, NoisyConjugatePGDMSampler
from .ddim import DDIM
from .ddrm import DDRM
from .dps import DPS
from .ndtm import NDTM
from .reddiff import REDDIFF


def build_algo(cg_model, cfg):
    return get_module("algo", cfg.algo.name)(cg_model, cfg)
