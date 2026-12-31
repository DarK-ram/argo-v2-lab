"""Pack a freshly fitted block into the native Swift conversion for the same Qwen4 base."""
from pathlib import Path
import hashlib,struct,sys
SWIFT_SHA='c49166b71df54c9eb5f22f704a6e575c89673e4c9e90f274c36b3b1a8e8c9399'
LAST=256+79*40
def check(raw):
    if (raw[:8]!=b'ZDTHIN01' or struct.unpack_from('<qq',raw,8)!=(len(raw),40)
            or raw[88:152].rstrip(b'\0')!=b'qwen4-35b.zdram'
            or raw[56:88]!=hashlib.sha256(raw[:56]+bytes(32)+raw[88:]).digest()):
        raise ValueError('File non valido o danneggiato')
def parts(raw):
    k,r,n,zero,t,d,u=struct.unpack_from('<4i3q',raw,LAST)
    if (k,r,n,zero,d,u,len(raw))!=(4096,32,2048,0,t+256,t+256+262144,t+256+262144+131072):
        raise ValueError('Formato della matrice inatteso')
    return raw[t:t+128],raw[t+128:d],raw[d:u],raw[u:]
def merge(swift, correction):
    a=Path(swift).read_bytes()
    b=Path(correction).read_bytes()
    if hashlib.sha256(a).hexdigest()!=SWIFT_SHA: raise ValueError('Versione di Swift errata')
    check(a)
    check(b)
    if a[24:56]!=b[24:56] or any(b[256:LAST]): raise ValueError('Matrici incompatibili')
    s,t=parts(a),parts(b)
    at=struct.unpack_from('<q',a,LAST+16)[0]
    h=bytearray(a[:at])
    d=at+512
    u=d+524288
    struct.pack_into('<4i3q',h,LAST,4096,64,2048,0,at,d,u)
    h+=s[0]+t[0]+s[1]+t[1]+s[2]+t[2]
    for j in range(0,131072,2048):h+=s[3][j:j+2048]+t[3][j:j+2048]
    root=Path(__file__).parent
    if (root/'out').is_dir(): root=root/'out'
    h+=b'\n'+(root/'NOTICE').read_bytes()+b'\n'+(root/'LICENSE').read_bytes()
    h+=bytes((-len(h))%64)
    struct.pack_into('<q',h,8,len(h))
    h[56:88]=bytes(32)
    h[56:88]=hashlib.sha256(h).digest()
    check(h)
    return bytes(h)
if __name__=='__main__':
    target=Path(sys.argv[3])
    raw=merge(sys.argv[1],sys.argv[2])
    with target.open('xb') as f:f.write(raw)
    print(target.name,len(raw),hashlib.sha256(raw).hexdigest())
