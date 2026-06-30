"""
Router: /api/data — cung cấp metadata về dataset.
"""
from fastapi import APIRouter, HTTPException, Query
from ..services.data_service import get_data_service

router = APIRouter(prefix="/api/data", tags=["data"])


@router.get("/items")
def get_items():
    """Trả về tất cả item_id duy nhất."""
    svc = get_data_service()
    return {"items": svc.get_items()}


@router.get("/stores")
def get_stores():
    """Trả về tất cả store_id duy nhất."""
    svc = get_data_service()
    return {"stores": svc.get_stores()}


@router.get("/stores/{item_id}")
def get_stores_for_item(item_id: str):
    """Trả về danh sách stores có bán item này."""
    svc = get_data_service()
    stores = svc.get_stores_for_item(item_id)
    if not stores:
        raise HTTPException(404, f"Không tìm thấy item_id: {item_id}")
    return {"item_id": item_id, "stores": stores}


@router.get("/search")
def search_series(
    q:        str = Query(default="", description="Prefix item_id"),
    store_id: str = Query(default="", description="Filter theo store"),
    limit:    int = Query(default=50, ge=1, le=200),
):
    """
    Tìm kiếm series — dùng cho autocomplete trên UI.
    Trả về list {item_id, store_id}.
    """
    svc = get_data_service()
    results = svc.search_series(
        item_id_prefix=q,
        store_id=store_id,
        limit=limit,
    )
    return {"results": results, "count": len(results)}


@router.get("/stats/{item_id}/{store_id}")
def get_series_stats(item_id: str, store_id: str):
    """
    Trả về thống kê nhanh của 1 series:
    total_days, date_range, mean_sales, zero_ratio, demand_type.
    """
    svc = get_data_service()
    stats = svc.get_series_stats(item_id, store_id)
    if not stats:
        raise HTTPException(
            404,
            f"Không tìm thấy series: {item_id} / {store_id}"
        )
    return stats


@router.get("/preview/{item_id}/{store_id}")
def get_series_preview(
    item_id:  str,
    store_id: str,
    days:     int = Query(default=180, ge=7, le=1941),
):
    """
    Trả về N ngày cuối của series để vẽ preview chart trước khi chạy forecast.
    """
    svc = get_data_service()
    series = svc.get_series(item_id, store_id)
    if series.empty:
        raise HTTPException(
            404, f"Không tìm thấy series: {item_id} / {store_id}"
        )

    preview = series.tail(days)[["date", "sales"]].copy()
    preview["date"] = preview["date"].dt.strftime("%Y-%m-%d")

    return {
        "item_id":  item_id,
        "store_id": store_id,
        "data":     preview.to_dict("records"),
    }


@router.get("/date-range")
def get_date_range():
    """Trả về ngày đầu và cuối của toàn dataset."""
    svc = get_data_service()
    return svc.get_date_range()
