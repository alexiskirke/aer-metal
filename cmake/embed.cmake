file(READ ${IN} CONTENT)
file(WRITE ${OUT} "// generated from kernels.metal -- do not edit\n#pragma once\nstatic const char *AER_METAL_KERNEL_SRC = R\"AERMETAL(${CONTENT})AERMETAL\";\n")
