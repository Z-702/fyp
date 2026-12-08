"""Fixed tract order shared by the occupancy builder and the model.

58 DeepWMA tracts: 8 commissural, 25 left, 25 right. LEFT[k] and RIGHT[k] are the
same tract in opposite hemispheres (used for asymmetry tokens).
"""
COMMISSURAL = ["T_CC1_comm", "T_CC2_comm", "T_CC3_comm", "T_CC4_comm", "T_CC5_comm",
               "T_CC6_comm", "T_CC7_comm", "T_MCP_comm"]
BILATERAL = ["AF", "CBLM", "CB", "CPC", "CR-F", "CR-P", "CST", "EC", "EmC", "ICP", "ILF",
             "IOFF", "MdLF", "PLIC", "SF", "SLF-III", "SLF-II", "SLF-I", "SO", "SP", "Sup",
             "TF", "TO", "TP", "UF"]
LEFT = [f"T_{n}_left" for n in BILATERAL]
RIGHT = [f"T_{n}_right" for n in BILATERAL]
TRACT_ORDER = COMMISSURAL + LEFT + RIGHT

N_COMM, N_PAIR = len(COMMISSURAL), len(BILATERAL)
N_TRACTS = len(TRACT_ORDER)
REGION_SLICES = (slice(0, N_COMM), slice(N_COMM, N_COMM+N_PAIR), slice(N_COMM+N_PAIR, N_TRACTS))

# Final MViT token grid: 320 input, patch stride 4, three 2x poolings -> 10x10, stride 32.
GRID, IMAGE = 10, 320
STRIDE = IMAGE // GRID

assert N_TRACTS == 58 and len(set(TRACT_ORDER)) == 58
