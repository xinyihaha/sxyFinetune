from modelscope.msdatasets import MsDataset

# 下载数据集
ds = MsDataset.load('AiNiklaus/school_math_0.25M')

# 保存到指定目录
save_path = "./train"
# 转换为 Hugging Face Dataset 格式
ds.save_to_disk(save_path)
print(f"微调结束, 数据集保存在{save_path}")

