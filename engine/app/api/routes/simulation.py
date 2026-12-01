"""Run BB84 simulations and look up past runs."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Response, status

from ...services.container import ServiceContainer
from ..deps import get_container
from ..schemas.simulation import SimulationListResponse, SimulationRequest, SimulationResponse

router = APIRouter(prefix="/simulation", tags=["simulation"])


@router.post("/run", response_model=SimulationResponse, summary="Run a BB84 simulation")
def run_simulation(req: SimulationRequest, c: ServiceContainer = Depends(get_container)) -> SimulationResponse:
    """Send qubits through the configured channel (and Eve, if any), then sift,
    estimate the QBER, decide whether the channel is secure and, if requested,
    distill a secret key. Key bits are never returned; use the `key_id`."""
    return c.simulation.run(req)


@router.get("", response_model=SimulationListResponse, summary="List recent simulations")
def list_simulations(
    limit: int = Query(50, ge=1, le=500), c: ServiceContainer = Depends(get_container)
) -> SimulationListResponse:
    return c.simulation.list(limit)


@router.get("/{simulation_id}", response_model=SimulationResponse, summary="Get one simulation")
def get_simulation(simulation_id: str, c: ServiceContainer = Depends(get_container)) -> SimulationResponse:
    return c.simulation.get(simulation_id)


@router.delete("/{simulation_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete a simulation")
def delete_simulation(simulation_id: str, c: ServiceContainer = Depends(get_container)) -> Response:
    c.simulation.delete(simulation_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
