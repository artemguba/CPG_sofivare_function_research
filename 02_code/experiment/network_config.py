"""Rybak2002 network topology, weights, and lesion groups."""

NEURON_NAMES = [
    "CPG_IN_Flex", "CPG_N_Flex", "Ib_IN_Flex", "Ia_IN_Flex", "MN_Flex", "R_Flex",
    "CPG_IN_Ext", "CPG_N_Ext", "Ib_IN_Ext", "Ia_IN_Ext", "MN_Ext", "R_Ext",
]

NEURON_TYPES = [
    "CH", "CH", "FS", "FS", "RS", "FS",
    "CH", "CH", "FS", "FS", "RS", "FS",
]

# 26 active connections — TZ values where specified, 0.5 otherwise
BASELINE_WEIGHTS = {
    "Ia_IN_Ext->CPG_IN_Flex": 0.5,
    "CPG_IN_Flex->CPG_N_Flex": 0.5,
    "CPG_N_Ext->CPG_N_Flex": 0.6,
    "Ib_IN_Ext->Ib_IN_Flex": 0.3,
    "CPG_N_Flex->Ia_IN_Flex": 0.5,
    "R_Flex->Ia_IN_Flex": 0.5,
    "Ia_IN_Ext->Ia_IN_Flex": 0.4,
    "CPG_N_Flex->MN_Flex": 0.5,
    "Ib_IN_Flex->MN_Flex": 0.5,
    "R_Flex->MN_Flex": 0.5,
    "Ia_IN_Ext->MN_Flex": 0.5,
    "MN_Flex->R_Flex": 0.5,
    "R_Ext->R_Flex": 0.5,
    "Ia_IN_Flex->CPG_IN_Ext": 0.5,
    "CPG_N_Flex->CPG_N_Ext": 0.8,
    "CPG_IN_Ext->CPG_N_Ext": 0.5,
    "Ib_IN_Flex->Ib_IN_Ext": 0.3,
    "Ia_IN_Flex->Ia_IN_Ext": 0.4,
    "CPG_N_Ext->Ia_IN_Ext": 0.5,
    "R_Ext->Ia_IN_Ext": 0.5,
    "Ia_IN_Flex->MN_Ext": 0.5,
    "CPG_N_Ext->MN_Ext": 0.5,
    "Ib_IN_Ext->MN_Ext": 0.5,
    "R_Ext->MN_Ext": 0.5,
    "R_Flex->R_Ext": 0.5,
    "MN_Ext->R_Ext": 0.5,
}

LESION_GROUPS = {
    "CPG": [
        "CPG_N_Flex->CPG_N_Ext",
        "CPG_N_Ext->CPG_N_Flex",
        "CPG_IN_Flex->CPG_N_Flex",
        "CPG_IN_Ext->CPG_N_Ext",
    ],
    "Ia": [k for k in BASELINE_WEIGHTS if "Ia_IN" in k],
    "Ib": [k for k in BASELINE_WEIGHTS if "Ib_IN" in k],
}
