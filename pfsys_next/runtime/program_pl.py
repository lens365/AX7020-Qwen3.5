"""Load an AX7020 PL image after booting with the display PL devices disabled."""
import array
import struct
import sys
from pathlib import Path

def check_test_boot():
    if sys.platform != 'linux':
        raise RuntimeError('Run this loader on the AX7020')
    with open('/proc/device-tree/qwen-prefill/compatible', 'rb') as f:
        binding = f.read().split(b'\0')[0]
    try:
        with open('/proc/device-tree/amba_pl/status', 'rb') as f:
            no_display = f.read().startswith(b'disabled\0')
    except OSError:
        no_display = False
    bindings = (b'qwen,pf2hp', b'qwen,pfover', b'qwen,pfphase3', b'qwen,pfdecode')
    if binding not in bindings or not no_display:
        raise RuntimeError('The temporary PL test device tree is required')


def read_payload(path):
    with Path(path).open('rb') as f:
        bit = f.read()

    p = 2 + struct.unpack_from('>H', bit)[0]
    if bit[p:p+2] != b'\0\1':
        raise ValueError('Invalid Xilinx bit header')
    p += 2
    for tag in b'abcd':
        if bit[p] != tag:
            raise ValueError('Invalid Xilinx bit header')
        p += 3 + struct.unpack_from('>H', bit, p+1)[0]
    if bit[p] != ord('e'):
        raise ValueError('Missing Xilinx bit payload')
    size = struct.unpack_from('>I', bit, p+1)[0]
    payload = bit[p+5:p+5+size]
    if len(payload) != size or size % 4 or b'\xaa\x99\x55\x66' not in payload[:512]:
        raise ValueError('Invalid Xilinx bit payload')
    words = array.array('I')
    words.frombytes(payload)
    if sys.byteorder == 'little':
        words.byteswap()
    data = words.tobytes() + b'\x00\x00\x00\x20'
    return data


def load_payload(data):
    with open('/dev/xdevcfg', 'wb', buffering=0) as f:
        if f.write(data) != len(data):
            raise IOError('The FPGA loader did not consume the complete bitstream')


if __name__ == '__main__':
    check_test_boot()
    data = read_payload(sys.argv[1])
    load_payload(data)
    print('PL image loaded', len(data), 'bytes')
