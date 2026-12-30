from pydantic import BaseModel
from typing import Optional, List


class EWSPayload(BaseModel):
    t: int                         
    p10: float                    
    p20: float                    
    p30: float                    
    alert: bool                    
    alert_level: str               
    imu_window: Optional[List] = None   


class StatusResponse(BaseModel):
    status: str


class CurrentStateResponse(BaseModel):
    running: bool
    t: int
    samples_collected: int
    samples_required: int
    current: Optional[EWSPayload] = None