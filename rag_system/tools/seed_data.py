"""Seed test data into the database (MySQL or SQLite)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.db.mysql_client import MySQLClient

FAQ_DATA = [
    ("如何重置密码？", "请前往 设置 → 账户安全 → 修改密码，按提示输入旧密码和新密码即可完成重置。", "dept_hr", 1),
    ("年假申请流程是什么？", "1. 登录OA系统 → 2. 提交年假申请表 → 3. 直属主管审批 → 4. HR备案。一般3个工作日内完成审批。", "dept_hr", 2),
    ("公司报销标准是什么？", "差旅报销标准：一线城市住宿≤500元/天，餐补≤100元/天。需保留发票，通过财务系统提交。", "dept_finance", 3),
    ("如何查看工资条？", "登录HR系统 → 薪酬查询 → 选择月份即可查看和下载工资条。", "dept_hr", 3),
    ("IT报修流程？", "1. 打开ITSM系统 → 2. 填写报修单 → 3. IT工程师接单 → 4. 维修完成确认。紧急情况拨打8888。", "dept_it", 1),
    ("新员工入职需要准备什么？", "1. 身份证原件+复印件 2. 学历证书 3. 银行卡 4. 一寸照片2张。入职当天HR会统一办理门禁和工牌。", "dept_hr", 1),
    ("项目立项审批流程？", "1. 撰写立项报告 → 2. 部门负责人签字 → 3. PMO审核 → 4. 总经理审批（金额>50万需董事会）", "dept_finance", 4),
    ("VPN连接不上怎么办？", "1. 检查网络连接 2. 重启VPN客户端 3. 尝试备用线路 4. 仍无法解决请联系IT热线8888", "dept_it", 1),
]

db = MySQLClient.get_instance()
print(f"Database: {db.backend}, entries before: {db.get_faq_count()}")

for question, answer, dept_id, min_level in FAQ_DATA:
    db.insert_faq(question, answer, dept_id, min_level)

print(f"Entries after seed: {db.get_faq_count()}")
print("Done.")
