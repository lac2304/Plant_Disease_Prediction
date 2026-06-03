import time
import asyncio

from functools import partial
from fastapi import APIRouter, File, UploadFile, HTTPException

# Import các Pydantic schema để type-hint và validate response
from ..schemas.prediction import (
    PredictionData,           # Schema kết quả 1 ảnh thành công
    BatchPredictionResponse,  # Schema response tổng thể (wrap tất cả kết quả)
    BatchPredictionItem,      # Schema wrapper mỗi ảnh (thành công hoặc lỗi)
)

from ..services import model_service

from ..config import ALLOWED_EXTENSIONS, MAX_FILE_SIZE, MAX_BATCH_SIZE

router = APIRouter(prefix="/predict", tags=["AI Inference"])


def _validate_extension(filename: str) -> bool:
    if not filename:
        return False  
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    return ext in ALLOWED_EXTENSIONS


@router.post(
    "/batch",                                   # Path: /predict/batch
    response_model=BatchPredictionResponse,     # Schema validate output
    summary="Nhận diện bệnh cây trồng (nhiều ảnh)",
    description=f"Tải lên tối đa {MAX_BATCH_SIZE} ảnh cùng lúc để nhận diện bệnh cho "
                "nhiều mẫu lá. Tất cả ảnh được xử lý cùng lúc (batch predict) để tối ưu tốc độ."
)
async def predict_batch(
    files: list[UploadFile] = File(
        ..., description=f"Danh sách ảnh lá cây (tối đa {MAX_BATCH_SIZE} file)"
    )
):
    if len(files) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,  # 400 = Bad Request: lỗi do phía client gửi dữ liệu không hợp lệ
            detail=f"Tối đa {MAX_BATCH_SIZE} ảnh mỗi lần. Nhận được: {len(files)}"
        )

    start_time = time.perf_counter()

    valid_indices = []

    valid_bytes = []

    results = [None] * len(files)

    for i, file in enumerate(files):
        if not _validate_extension(file.filename):
           
            results[i] = BatchPredictionItem(
                filename=file.filename or "unknown",  # Nếu filename là None → dùng "unknown"
                status="error",
                message=f"Định dạng không hỗ trợ. Chấp nhận: {', '.join(ALLOWED_EXTENSIONS)}"
            )
            continue 

        # Đọc nội dung file
        try:
            image_bytes = await file.read()
        except Exception as e:
            results[i] = BatchPredictionItem(
                filename=file.filename or "unknown",
                status="error",
                message=f"Lỗi xử lý ảnh: Tệp bị hỏng hoặc không thể đọc: {e}"
            )
            continue

        if len(image_bytes) > MAX_FILE_SIZE:
            results[i] = BatchPredictionItem(
                filename=file.filename or "unknown",
                status="error",
                message="File vượt quá 10MB"  
            )
            continue  

        valid_indices.append(i)          
        valid_bytes.append(image_bytes)  

    # Chỉ chạy nếu có ít nhất 1 ảnh vượt qua validate
    if valid_bytes:
        loop = asyncio.get_event_loop()

        try:
            batch_results = await loop.run_in_executor(
                None,
                partial(model_service.predict_batch_from_bytes, valid_bytes)
            )
            for idx, pred in zip(valid_indices, batch_results):
                filename = files[idx].filename or "unknown"
                if "error" in pred:
                    results[idx] = BatchPredictionItem(
                        filename=filename,
                        status="error",
                        message=pred["error"]
                    )
                else:
                    results[idx] = BatchPredictionItem(
                        filename=filename,
                        status="success",
                        data=PredictionData(
                            label=pred["label"],
                            confidence=f"{pred['score']}%",
                            inference_time=f"{time.perf_counter() - start_time:.4f}s",
                            recommendation=pred["advice"]
                        )
                    )
        except Exception as e:
            for idx in valid_indices:
                results[idx] = BatchPredictionItem(
                    filename=files[idx].filename or "unknown",
                    status="error",
                    message=f"Lỗi xử lý: {e}"
                )
    # Tổng hợp thống kê
    success_count = sum(1 for r in results if r and r.status == "success")

    # Số ảnh thất bại = tổng - thành công
    fail_count = len(files) - success_count

    # Trả về response tổng thể
    return BatchPredictionResponse(
        status="success" if success_count > 0 else "error",
        total=len(files),          # Tổng số ảnh nhận được từ client
        successful=success_count,  # Số ảnh dự đoán thành công
        failed=fail_count,         # Số ảnh thất bại
        results=results            # Danh sách kết quả chi tiết từng ảnh
    )

