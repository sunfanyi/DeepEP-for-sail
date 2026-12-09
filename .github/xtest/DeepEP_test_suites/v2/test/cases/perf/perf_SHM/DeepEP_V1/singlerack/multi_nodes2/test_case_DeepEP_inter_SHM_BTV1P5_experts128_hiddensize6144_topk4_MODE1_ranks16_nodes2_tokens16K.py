metadata = dict(
    name="test_ppu_inter_SHM_BTV1P5_experts128_hiddensize6144_MODE1_ranks16_nodes2_tokens16K",
    creator="DeepEP CI",
)

labels = ["DeepEP_perf", "daily"]

work_root = "DeepEP/tests"
case_name = "test_ppu_inter_SHM_BTV1P5_experts128_hiddensize6144_MODE1_ranks16_nodes2_tokens16K"
command = "python /home/image/DeepEP/tests/test_internode.py --num-experts 128 --hidden-size 6144 --num-pernode 8 --num-tokens 16K --MODE 1 --num-topk 4"
pipeline = [
    dict(
        type="DeepEP_perf.OnePlanRunner",
        case_name=case_name,
        work_root=work_root,
        mpi_command=command,
    ),
    dict(
        type="DeepEP_perf.DeepEPDataCollector",
        category="DeepEP_perf",
    ),
    dict(
        type="ppu.UploadResult",
        suite="DeepEP",
        category="internode",
        run_type="performance",
    ),
]
