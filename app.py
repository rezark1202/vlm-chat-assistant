"""
主应用入口
基于Gradio构建的智能图文问答助手Web界面
支持多会话管理、图片缩略图显示、历史持久化
"""
import os
import sys
import logging

# 在导入任何第三方库之前，彻底抑制调试输出
os.environ["OPENAI_LOG"] = "error"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
logging.disable(logging.DEBUG)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import gradio as gr

from src.api_client import VLMAPIClient
from src.chat_manager import ChatManager
from src.image_processor import ImageProcessor
from src.config import GRADIO_SERVER_NAME, GRADIO_SERVER_PORT, GRADIO_SHARE


class VLMChatAssistant:
    """VLM聊天助手应用"""

    def __init__(self):
        """初始化应用"""
        self.api_client = VLMAPIClient()
        self.chat_manager = ChatManager()
        self.image_processor = ImageProcessor()

        # 清理过期会话
        self.chat_manager.cleanup_expired_sessions()

        # 使用当前会话（如果没有则创建新的）
        if not self.chat_manager.current_session_id:
            self.chat_manager.create_session()

    def process_query(self, image, question, chatbot_history):
        """处理用户查询"""
        session_id = self.chat_manager.current_session_id

        if not question and not image:
            return chatbot_history, image

        # 如果只上传图片没有输入问题，默认提问
        if image and not question:
            question = "请描述这张图片的内容"

        current_image = None
        if image:
            is_valid, messages = self.image_processor.validate_image(image)
            if not is_valid:
                error_msg = "图片验证失败:\n" + "\n".join(messages)
                chatbot_history.append({"role": "user", "content": question or "上传图片"})
                chatbot_history.append({"role": "assistant", "content": error_msg})
                return chatbot_history, None
            current_image = image

        # 获取当前图片（用于后续追问）
        session_image = self.chat_manager.get_current_image()
        use_image = current_image or session_image

        # 获取对话历史
        history = self.chat_manager.get_history(session_id, format_for_api=True)

        try:
            self.chat_manager.add_message(session_id, 'user', question, image_path=current_image)
            response = self.api_client.call_api(image_path=use_image, question=question, history=history)
            self.chat_manager.add_message(session_id, 'assistant', response)

            # 使用format_for_chatbot显示图片缩略图
            chatbot_history = self.chat_manager.format_for_chatbot(session_id)

        except Exception as e:
            error_msg = f"API调用失败: {str(e)}"
            chatbot_history.append({"role": "user", "content": question or "上传图片"})
            chatbot_history.append({"role": "assistant", "content": error_msg})

        return chatbot_history, None

    def update_image(self, image):
        """重新上传图片（更换当前图片）"""
        session_id = self.chat_manager.current_session_id

        if image:
            is_valid, messages = self.image_processor.validate_image(image)
            if not is_valid:
                return None, "图片验证失败: " + "; ".join(messages)

            self.chat_manager.update_current_image(session_id, image)
            thumbnail = self.chat_manager.get_current_image_thumbnail()
            return image, "图片已更新，可以继续提问"

        return None, ""

    def clear_chat(self):
        """清空当前对话历史"""
        self.chat_manager.clear_history()
        return [], None

    def create_new_session(self):
        """创建新会话"""
        new_session_id = self.chat_manager.create_session()
        session_list = self.chat_manager.get_all_sessions()
        choices = [s['name'] for s in session_list]
        current_session = self.chat_manager.get_current_session()
        current_name = current_session['name'] if current_session else ""
        return [], None, gr.Dropdown(choices=choices, value=current_name)

    def switch_session(self, session_name):
        """切换会话"""
        sessions = self.chat_manager.get_all_sessions()
        for s in sessions:
            if s['name'] == session_name:
                self.chat_manager.set_current_session(s['session_id'])
                break

        chatbot_history = self.chat_manager.format_for_chatbot()
        current_image = self.chat_manager.get_current_image()
        return chatbot_history, current_image

    def delete_session(self, session_name):
        """删除会话"""
        sessions = self.chat_manager.get_all_sessions()
        for s in sessions:
            if s['name'] == session_name:
                self.chat_manager.delete_session(s['session_id'])
                break

        session_list = self.chat_manager.get_all_sessions()
        choices = [s['name'] for s in session_list]
        chatbot_history = self.chat_manager.format_for_chatbot()
        current_image = self.chat_manager.get_current_image()
        current_session = self.chat_manager.get_current_session()
        current_name = current_session['name'] if current_session else ""

        return chatbot_history, current_image, gr.Dropdown(choices=choices, value=current_name)

    def rename_session(self, old_name, new_name):
        """重命名会话"""
        if not new_name or not new_name.strip():
            session_list = self.chat_manager.get_all_sessions()
            choices = [s['name'] for s in session_list]
            return gr.Dropdown(choices=choices), "名称不能为空"

        sessions = self.chat_manager.get_all_sessions()
        for s in sessions:
            if s['name'] == old_name:
                self.chat_manager.rename_session(s['session_id'], new_name.strip())
                break

        session_list = self.chat_manager.get_all_sessions()
        choices = [s['name'] for s in session_list]
        current_session = self.chat_manager.get_current_session()
        current_name = current_session['name'] if current_session else ""
        return gr.Dropdown(choices=choices, value=current_name), f"已重命名为: {new_name.strip()}"

    def get_session_choices(self):
        """获取会话选择列表"""
        sessions = self.chat_manager.get_all_sessions()
        return [s['name'] for s in sessions]

    def create_interface(self):
        """创建Gradio界面"""
        with gr.Blocks(title="智能图文问答助手") as demo:
            gr.Markdown("""
            # 基于VLM的智能图文问答助手

            基于 **Qwen-VL-Plus**，支持：
            - [图片] 上传图片（自然场景、文档截图）
            - [对话] 多轮对话问答
            - [管理] 多会话管理、历史持久化

            **提示**: 上传图片后可直接追问，无需重复上传
            """)

            # 会话管理区域
            with gr.Row():
                session_dropdown = gr.Dropdown(
                    choices=self.get_session_choices(),
                    value=self.chat_manager.get_current_session()['name'] if self.chat_manager.get_current_session() else "",
                    label="当前对话",
                    scale=2
                )
                with gr.Row(scale=1):
                    new_session_btn = gr.Button("新建对话", size="sm")
                    delete_session_btn = gr.Button("删除对话", size="sm", variant="secondary")

            # 重命名区域
            with gr.Row():
                rename_input = gr.Textbox(label="新名称", placeholder="输入新的对话名称...", scale=2)
                rename_btn = gr.Button("重命名", size="sm", scale=1)
                rename_status = gr.Textbox(label="", visible=False)

            # 当前图片预览
            current_image_display = gr.Image(
                value=self.chat_manager.get_current_image(),
                label="当前图片（可重新上传替换）",
                height=150
            )
            update_image_btn = gr.Button("更新图片", size="sm")
            image_status = gr.Textbox(label="状态", visible=True, interactive=False)

            with gr.Row():
                # 左侧：对话历史
                with gr.Column(scale=2):
                    chatbot = gr.Chatbot(label="对话历史", height=450, show_label=True)

                # 右侧：输入区域
                with gr.Column(scale=1):
                    image_input = gr.Image(type="filepath", label="上传新图片")
                    question_input = gr.Textbox(label="输入问题", placeholder="请输入您的问题...", lines=3)

                    with gr.Row():
                        submit_btn = gr.Button("提交", variant="primary")
                        clear_btn = gr.Button("清空对话")

            # 示例区域
            gr.Markdown("### 示例问题")
            gr.Examples(
                examples=[
                    ["这张图片里有什么？"],
                    ["图片中的文字内容是什么？"],
                    ["请描述图片中的场景"],
                    ["这个商品的品牌是什么？"],
                ],
                inputs=question_input
            )

            # 绑定事件
            submit_btn.click(
                fn=self.process_query,
                inputs=[image_input, question_input, chatbot],
                outputs=[chatbot, image_input]
            )

            question_input.submit(
                fn=self.process_query,
                inputs=[image_input, question_input, chatbot],
                outputs=[chatbot, image_input]
            )

            clear_btn.click(
                fn=self.clear_chat,
                inputs=[],
                outputs=[chatbot, image_input]
            )

            # 更新图片按钮
            update_image_btn.click(
                fn=self.update_image,
                inputs=[image_input],
                outputs=[current_image_display, image_status]
            )

            # 会话管理
            new_session_btn.click(
                fn=self.create_new_session,
                inputs=[],
                outputs=[chatbot, image_input, session_dropdown]
            )

            session_dropdown.change(
                fn=self.switch_session,
                inputs=[session_dropdown],
                outputs=[chatbot, current_image_display]
            )

            delete_session_btn.click(
                fn=self.delete_session,
                inputs=[session_dropdown],
                outputs=[chatbot, current_image_display, session_dropdown]
            )

            rename_btn.click(
                fn=self.rename_session,
                inputs=[session_dropdown, rename_input],
                outputs=[session_dropdown, rename_status]
            )

            gr.Markdown("""
            ---
            **配置**: 需设置 `DASHSCOPE_API_KEY` 环境变量
            ```bash
            Windows: set DASHSCOPE_API_KEY=your-api-key
            ```
            **历史保存**: 对话历史自动保存到 data/sessions/ 目录
            """)

        return demo

    def run(self):
        """运行应用"""
        success, message = self.api_client.test_connection()
        if success:
            print("[OK] API连接测试成功！")
        else:
            print(f"[WARN] API连接测试失败: {message}")

        demo = self.create_interface()
        print(f"[INFO] 启动Gradio服务器: http://{GRADIO_SERVER_NAME}:{GRADIO_SERVER_PORT}")
        demo.launch(
            server_name=GRADIO_SERVER_NAME,
            server_port=GRADIO_SERVER_PORT,
            share=GRADIO_SHARE
        )


def main():
    """主函数"""
    if not os.getenv('DASHSCOPE_API_KEY'):
        print("[ERROR] 未设置 DASHSCOPE_API_KEY 环境变量")
        print("请设置环境变量后运行:")
        print("  Windows: set DASHSCOPE_API_KEY=your-api-key")
        return

    assistant = VLMChatAssistant()
    assistant.run()


if __name__ == "__main__":
    main()