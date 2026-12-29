import pandas as pd
data =  pd.read_csv("D:/2024-xzj/AttentionAE-sc-main/embedding/Romanov-numpy.csv",sep=",")
# data =  pd.read_csv("D:/2024-xzj/data-scea-mod/Romanov/hidden_Romanov.csv",sep="\t")
print(data.dtypes)
print(data.shape)


# # 将数据转换为NumPy数组
# data_array = data.values

# # 将NumPy数组转换为DataFrame（如果需要）
# data_df = pd.DataFrame(data_array)
# data.to_csv("D:/2024-xzj/AttentionAE-sc-main/embedding/Romanov-numpy.csv",sep="\t", index=False)
# print("yes")

# 将数据转换为列表
# data_list = data.values.tolist()
# print("Data as list:", data_list)

import pandas as pd

# 读取CSV文件


# 检查每一列的数据类型
for column in data.columns:
    if pd.api.types.is_numeric_dtype(data[column]):
        print(f"{column} 是数值型数据")
    else:
        print(f"{column} 不是数值型数据")


# 打印所有列名
print(data.columns)


# # 尝试将某一列转换为数值型
# column_to_convert = [',0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63']
# data[column_to_convert] = pd.to_numeric(data[column_to_convert], errors='coerce')
#
# # 检查转换后的数据类型
# print(f"{column_to_convert} 现在是数值型数据")
