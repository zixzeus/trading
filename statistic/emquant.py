import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from EmQuantAPI import *
from utils.credentials import get_emquant_credentials

_emquant_user, _emquant_pwd = get_emquant_credentials()
loginresult = c.start(_emquant_user, _emquant_pwd)
#loginresult为c.EmQuantData类型数据
print (loginresult)