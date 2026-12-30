import asyncio
from typing import Optional, Dict, Any


class GlobalState:
    def __init__(self):
        self.running: bool = False
        self.t: int = 0

        self.lock = asyncio.Lock()
        self.clients: set = set()

        self.encoder = None         
        self.lgbm: Dict[int, Any] = {}  
        self.scaler = None 
        self.sensor = None           
        self.buffer = None           
        self.current: Optional[Dict] = None  
        self.samples_collected: int = 0
        self.samples_required: int = 0
        self.meta: Dict = {}
        self.thresholds: Dict[int, float] = {10: 0.38, 20: 0.68, 30: 0.45}
        self.flight_thresholds: Dict[int, float] = {10: 0.378, 20: 0.40, 30: 0.60}


STATE = GlobalState()