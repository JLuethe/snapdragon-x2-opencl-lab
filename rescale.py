"""Generate split float constants for the AArch64 32-interval expf approximation."""
from struct import pack, unpack


def split(x):
    hi, = unpack("f", pack("f", x))
    return "(float2)(" + hi.hex() + "f, " + (x-hi).hex() + "f)"


print("constant float2 powers[32] = {")
for i in range(32):
    print("    " + split(2**(i/32)) + ",")
print("};")
# Numeric parameters checked against the local AArch64 libm expf.
for name, x in zip(("INV", "C3", "C2", "C1"), ("0x1.71547652b82fep+5", "0x1.c6af84b912394p-20",
                                                "0x1.ebfce50fac4f3p-13", "0x1.62e42ff0c52d6p-6")):
    print("#define LAB_" + name + " " + split(float.fromhex(x)))
