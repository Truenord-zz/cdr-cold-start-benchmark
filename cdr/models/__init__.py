"""
The CDR models in the order they are trained.
"""
from cdr.models.emcdr import EmcdrModel
from cdr.models.ptupcdr import PtupcdrModel
from cdr.models.sscdr import SscdrModel, SscdrNaiveModel

from cdr.models.setcdr_p import SetCDRModelP
from cdr.models.setcdr_a import SetCDRModelA

from cdr.models.tmcdr import TmcdrModel
from cdr.models.dmcdr import DMCDRModel
from cdr.models.dmcdr_official import DMCDROfficialModel

CDR_MODELS = {
    "EMCDR": EmcdrModel,
    "PTUPCDR": PtupcdrModel,
    "SSCDR-naive": SscdrNaiveModel,
    "SSCDR": SscdrModel,
    "SetCDR-P": SetCDRModelP.FromRunner,
    "SetCDR-A": SetCDRModelA.FromRunner,
    "TMCDR": TmcdrModel,
    "DMCDR": DMCDRModel,
    "DMCDR-official": DMCDROfficialModel,
}