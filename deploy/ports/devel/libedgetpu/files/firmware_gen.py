import sys
data = open(sys.argv[1], "rb").read()
for i in range(0, len(data), 12):
    sys.stdout.write("  " + ", ".join("0x%02x" % b for b in data[i:i+12]) + ",\n")
