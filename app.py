import customtkinter as ctk
import threading
import queue

from similarity import compare_sentences


# ==========================================
# APPLICATION SETTINGS
# ==========================================

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

BG = "#0D0B17"
CARD = "#151124"
CARD_ALT = "#1D1730"
INPUT = "#211A36"
BORDER = "#352750"

PURPLE = "#A78BFA"
PINK = "#F472B6"
CYAN = "#5EEAD4"
GREEN = "#4ADE80"
ORANGE = "#FBBF24"
RED = "#FB7185"

WHITE = "#F8FAFC"
MUTED = "#A6A0B8"
DIM = "#77718C"


# ==========================================
# MAIN APPLICATION
# ==========================================

class SimilarityApp(ctk.CTk):

    def __init__(self):

        super().__init__()

        self.title(
            "Sentence Similarity Detector"
        )

        self.geometry("1450x900")

        self.minsize(950, 700)

        self.configure(fg_color=BG)

        self.current_result = None

        self.result_queue = queue.Queue()

        self.request_id = 0

        self.examples = [
            (
                "I love coding",
                "I love programming"
            ),
            (
                "I love coding",
                "I hate coding"
            ),
            (
                "Artificial intelligence is amazing",
                "AI is fascinating"
            ),
            (
                "Python is easy to learn",
                "Learning Python is simple"
            ),
            (
                "The cat sleeps on the sofa",
                "The dog rests on the couch"
            ),
            (
                "I enjoy playing cricket",
                "The weather is beautiful today"
            )
        ]

        self.example_index = 0

        self.build_interface()

        self.bind(
            "<Control-Return>",
            lambda event: self.calculate()
        )

        self.after(100, self.check_results)


    # ======================================
    # REUSABLE COMPONENTS
    # ======================================

    def make_card(self, parent):

        return ctk.CTkFrame(
            parent,
            fg_color=CARD,
            corner_radius=22,
            border_width=1,
            border_color=BORDER
        )


    def heading(
        self,
        parent,
        title,
        subtitle=""
    ):

        ctk.CTkLabel(
            parent,
            text=title,
            font=("Segoe UI", 23, "bold"),
            text_color=WHITE,
            anchor="w"
        ).pack(
            fill="x",
            padx=24,
            pady=(20, 3)
        )

        if subtitle:

            ctk.CTkLabel(
                parent,
                text=subtitle,
                font=("Segoe UI", 13),
                text_color=MUTED,
                anchor="w",
                wraplength=1000,
                justify="left"
            ).pack(
                fill="x",
                padx=24,
                pady=(0, 15)
            )


    def create_textbox(
        self,
        parent,
        height=120
    ):

        return ctk.CTkTextbox(
            parent,
            height=height,
            fg_color=INPUT,
            border_color=BORDER,
            border_width=1,
            corner_radius=14,
            text_color=WHITE,
            font=("Segoe UI", 16),
            wrap="word"
        )


    def create_stat(
        self,
        parent,
        column,
        title,
        color
    ):

        card = self.make_card(parent)

        card.grid(
            row=0,
            column=column,
            padx=6,
            pady=6,
            sticky="nsew"
        )

        value = ctk.CTkLabel(
            card,
            text="—",
            font=("Segoe UI", 32, "bold"),
            text_color=color
        )

        value.pack(pady=(17, 3))

        ctk.CTkLabel(
            card,
            text=title,
            text_color=MUTED,
            font=("Segoe UI", 12)
        ).pack(pady=(0, 17))

        return value


    def update_textbox(
        self,
        textbox,
        text
    ):

        textbox.configure(state="normal")

        textbox.delete("1.0", "end")

        textbox.insert("1.0", text)

        textbox.configure(state="disabled")


    # ======================================
    # BUILD COMPLETE INTERFACE
    # ======================================

    def build_interface(self):

        self.scroll = ctk.CTkScrollableFrame(
            self,
            fg_color=BG,
            corner_radius=0
        )

        self.scroll.pack(
            fill="both",
            expand=True,
            padx=15,
            pady=10
        )

        self.scroll.grid_columnconfigure(
            0,
            weight=1
        )

        self.build_header()

        self.build_input_section()

        self.build_result_section()

        self.build_statistics()

        self.build_word_analysis()

        self.build_vector_analysis()

        self.build_formula_section()

        self.build_workflow()

        self.build_about()


    # ======================================
    # HEADER
    # ======================================

    def build_header(self):

        header = ctk.CTkFrame(
            self.scroll,
            fg_color="transparent"
        )

        header.grid(
            row=0,
            column=0,
            sticky="ew",
            padx=18,
            pady=(18, 15)
        )

        header.grid_columnconfigure(
            1,
            weight=1
        )

        logo = ctk.CTkFrame(
            header,
            width=72,
            height=72,
            corner_radius=20,
            fg_color=PURPLE
        )

        logo.grid(
            row=0,
            column=0,
            padx=(0, 16)
        )

        logo.grid_propagate(False)

        ctk.CTkLabel(
            logo,
            text="A·B",
            text_color=BG,
            font=("Segoe UI", 25, "bold")
        ).place(
            relx=0.5,
            rely=0.5,
            anchor="center"
        )

        title_frame = ctk.CTkFrame(
            header,
            fg_color="transparent"
        )

        title_frame.grid(
            row=0,
            column=1,
            sticky="w"
        )

        ctk.CTkLabel(
            title_frame,
            text="Sentence Similarity Detector",
            text_color=WHITE,
            font=("Segoe UI", 36, "bold")
        ).pack(anchor="w")

        ctk.CTkLabel(
            title_frame,
            text=(
                "Understanding Language "
                "Through Linear Algebra & AI"
            ),
            text_color=MUTED,
            font=("Segoe UI", 15)
        ).pack(anchor="w")

        ctk.CTkLabel(
            header,
            text="NLP  ×  LINEAR ALGEBRA  ×  AI",
            fg_color=CARD_ALT,
            corner_radius=20,
            text_color=CYAN,
            font=("Segoe UI", 12, "bold"),
            padx=18,
            pady=10
        ).grid(
            row=0,
            column=2,
            padx=10
        )


    # ======================================
    # INPUT SECTION
    # ======================================

    def build_input_section(self):

        card = self.make_card(self.scroll)

        card.grid(
            row=1,
            column=0,
            sticky="ew",
            padx=18,
            pady=8
        )

        self.heading(
            card,
            "Compare two sentences",
            "Enter your text and choose a comparison method."
        )

        mode_frame = ctk.CTkFrame(
            card,
            fg_color="transparent"
        )

        mode_frame.pack(
            fill="x",
            padx=24,
            pady=(0, 15)
        )

        ctk.CTkLabel(
            mode_frame,
            text="COMPARISON MODE",
            text_color=MUTED,
            font=("Segoe UI", 12, "bold")
        ).pack(
            side="left",
            padx=(0, 15)
        )

        self.mode_selector = ctk.CTkSegmentedButton(
            mode_frame,
            values=[
                "Mathematical",
                "AI Semantic"
            ],
            selected_color=PURPLE,
            selected_hover_color="#8B5CF6",
            unselected_color=CARD_ALT,
            unselected_hover_color=INPUT,
            text_color=WHITE,
            font=("Segoe UI", 14, "bold"),
            command=self.change_mode
        )

        self.mode_selector.pack(
            side="left"
        )

        self.mode_selector.set(
            "Mathematical"
        )

        self.mode_description = ctk.CTkLabel(
            card,
            text=(
                "Binary Bag of Words • "
                "Word overlap • "
                "Dot Product • "
                "Cosine Similarity"
            ),
            text_color=CYAN,
            font=("Segoe UI", 13),
            anchor="w"
        )

        self.mode_description.pack(
            fill="x",
            padx=24,
            pady=(0, 15)
        )

        inputs = ctk.CTkFrame(
            card,
            fg_color="transparent"
        )

        inputs.pack(
            fill="x",
            padx=24
        )

        inputs.grid_columnconfigure(
            (0, 1),
            weight=1
        )

        ctk.CTkLabel(
            inputs,
            text="Sentence 01",
            text_color=PURPLE,
            font=("Segoe UI", 15, "bold"),
            anchor="w"
        ).grid(
            row=0,
            column=0,
            sticky="w",
            padx=(0, 8),
            pady=(0, 8)
        )

        ctk.CTkLabel(
            inputs,
            text="Sentence 02",
            text_color=PINK,
            font=("Segoe UI", 15, "bold"),
            anchor="w"
        ).grid(
            row=0,
            column=1,
            sticky="w",
            padx=(8, 0),
            pady=(0, 8)
        )

        self.input1 = self.create_textbox(
            inputs
        )

        self.input1.grid(
            row=1,
            column=0,
            sticky="ew",
            padx=(0, 8)
        )

        self.input2 = self.create_textbox(
            inputs
        )

        self.input2.grid(
            row=1,
            column=1,
            sticky="ew",
            padx=(8, 0)
        )

        self.count1 = ctk.CTkLabel(
            inputs,
            text="0 words • 0 characters",
            text_color=DIM,
            anchor="w"
        )

        self.count1.grid(
            row=2,
            column=0,
            sticky="w",
            pady=8
        )

        self.count2 = ctk.CTkLabel(
            inputs,
            text="0 words • 0 characters",
            text_color=DIM,
            anchor="w"
        )

        self.count2.grid(
            row=2,
            column=1,
            sticky="w",
            padx=8,
            pady=8
        )

        self.input1.bind(
            "<KeyRelease>",
            lambda event: self.update_counts()
        )

        self.input2.bind(
            "<KeyRelease>",
            lambda event: self.update_counts()
        )

        buttons = ctk.CTkFrame(
            card,
            fg_color="transparent"
        )

        buttons.pack(
            fill="x",
            padx=24,
            pady=(10, 18)
        )

        self.compare_button = ctk.CTkButton(
            buttons,
            text="Compare Sentences",
            command=self.calculate,
            height=48,
            width=220,
            corner_radius=12,
            fg_color=PURPLE,
            hover_color="#8B5CF6",
            text_color=BG,
            font=("Segoe UI", 15, "bold")
        )

        self.compare_button.pack(
            side="left",
            padx=(0, 10)
        )

        ctk.CTkButton(
            buttons,
            text="Try Example",
            command=self.load_example,
            height=48,
            width=130,
            fg_color=CARD_ALT,
            hover_color=INPUT,
            text_color=WHITE,
            corner_radius=12
        ).pack(
            side="left",
            padx=(0, 10)
        )

        ctk.CTkButton(
            buttons,
            text="Clear",
            command=self.clear_all,
            height=48,
            width=100,
            fg_color=CARD_ALT,
            hover_color=INPUT,
            text_color=WHITE,
            corner_radius=12
        ).pack(
            side="left"
        )

        self.status = ctk.CTkLabel(
            card,
            text="Ready to analyze.",
            text_color=MUTED,
            font=("Segoe UI", 13),
            anchor="w"
        )

        self.status.pack(
            fill="x",
            padx=24,
            pady=(0, 18)
        )

        self.load_example()


    # ======================================
    # SIMILARITY RESULT
    # ======================================

    def build_result_section(self):

        card = self.make_card(self.scroll)

        card.grid(
            row=2,
            column=0,
            sticky="ew",
            padx=18,
            pady=8
        )

        self.heading(
            card,
            "Similarity Result",
            "Explore the relationship between both sentences."
        )

        content = ctk.CTkFrame(
            card,
            fg_color="transparent"
        )

        content.pack(
            fill="x",
            padx=25,
            pady=(5, 24)
        )

        score_card = ctk.CTkFrame(
            content,
            width=230,
            height=170,
            corner_radius=22,
            fg_color=CARD_ALT
        )

        score_card.pack(
            side="left",
            padx=(0, 24)
        )

        score_card.pack_propagate(False)

        self.score_label = ctk.CTkLabel(
            score_card,
            text="—",
            text_color=GREEN,
            font=("Segoe UI", 52, "bold")
        )

        self.score_label.pack(
            pady=(24, 0)
        )

        ctk.CTkLabel(
            score_card,
            text="SIMILARITY SCORE",
            text_color=MUTED,
            font=("Segoe UI", 12, "bold")
        ).pack(pady=5)

        right = ctk.CTkFrame(
            content,
            fg_color="transparent"
        )

        right.pack(
            side="left",
            fill="both",
            expand=True
        )

        self.category_label = ctk.CTkLabel(
            right,
            text="Waiting for comparison",
            text_color=ORANGE,
            font=("Segoe UI", 25, "bold"),
            anchor="w"
        )

        self.category_label.pack(
            fill="x",
            pady=(5, 18)
        )

        self.progress = ctk.CTkProgressBar(
            right,
            height=18,
            corner_radius=12,
            fg_color=CARD_ALT,
            progress_color=GREEN
        )

        self.progress.pack(
            fill="x",
            pady=(0, 15)
        )

        self.progress.set(0)

        self.result_description = ctk.CTkLabel(
            right,
            text=(
                "Your calculated similarity "
                "will appear here."
            ),
            text_color=MUTED,
            font=("Segoe UI", 14),
            anchor="w",
            justify="left",
            wraplength=800
        )

        self.result_description.pack(
            fill="x"
        )


    # ======================================
    # STATISTICS
    # ======================================

    def build_statistics(self):

        frame = ctk.CTkFrame(
            self.scroll,
            fg_color="transparent"
        )

        frame.grid(
            row=3,
            column=0,
            sticky="ew",
            padx=12,
            pady=8
        )

        frame.grid_columnconfigure(
            (0, 1, 2, 3, 4),
            weight=1
        )

        self.stat_dot = self.create_stat(
            frame,
            0,
            "Dot Product",
            CYAN
        )

        self.stat_mag1 = self.create_stat(
            frame,
            1,
            "Magnitude A",
            PURPLE
        )

        self.stat_mag2 = self.create_stat(
            frame,
            2,
            "Magnitude B",
            PINK
        )

        self.stat_shared = self.create_stat(
            frame,
            3,
            "Shared Words",
            GREEN
        )

        self.stat_dimensions = self.create_stat(
            frame,
            4,
            "Vector Dimensions",
            ORANGE
        )


    # ======================================
    # WORD ANALYSIS
    # ======================================

    def build_word_analysis(self):

        card = self.make_card(self.scroll)

        card.grid(
            row=4,
            column=0,
            sticky="ew",
            padx=18,
            pady=8
        )

        self.heading(
            card,
            "Word Overlap Analysis",
            "Compare shared and unique words."
        )

        self.word_output = self.create_textbox(
            card,
            height=140
        )

        self.word_output.pack(
            fill="x",
            padx=24,
            pady=(0, 24)
        )

        self.update_textbox(
            self.word_output,
            "Word analysis will appear after comparison."
        )


    # ======================================
    # VECTOR ANALYSIS
    # ======================================

    def build_vector_analysis(self):

        card = self.make_card(self.scroll)

        card.grid(
            row=5,
            column=0,
            sticky="ew",
            padx=18,
            pady=8
        )

        self.heading(
            card,
            "Vector Analysis",
            "Understand how sentences become numerical vectors."
        )

        self.vector_output = self.create_textbox(
            card,
            height=340
        )

        self.vector_output.configure(
            font=("Consolas", 13)
        )

        self.vector_output.pack(
            fill="x",
            padx=24,
            pady=(0, 24)
        )

        self.update_textbox(
            self.vector_output,
            "Vector calculations will appear here."
        )


    # ======================================
    # FORMULA SECTION
    # ======================================

    def build_formula_section(self):

        card = self.make_card(self.scroll)

        card.grid(
            row=6,
            column=0,
            sticky="ew",
            padx=18,
            pady=8
        )

        self.heading(
            card,
            "Formula and Calculation",
            "Your actual values substituted step by step."
        )

        self.formula_output = self.create_textbox(
            card,
            height=330
        )

        self.formula_output.configure(
            font=("Consolas", 15)
        )

        self.formula_output.pack(
            fill="x",
            padx=24,
            pady=(0, 24)
        )

        self.update_textbox(
            self.formula_output,
            (
                "Cosine Similarity = "
                "(A · B) / (||A|| × ||B||)"
            )
        )


    # ======================================
    # HOW IT WORKS
    # ======================================

    def build_workflow(self):

        card = self.make_card(self.scroll)

        card.grid(
            row=7,
            column=0,
            sticky="ew",
            padx=18,
            pady=8
        )

        self.heading(
            card,
            "How It Works",
            "Eight steps from text to similarity score."
        )

        steps = [
            "Accept two sentences",
            "Preprocess input text",
            "Select representation method",
            "Generate sentence vectors",
            "Calculate dot product",
            "Calculate vector magnitudes",
            "Apply cosine similarity",
            "Display similarity percentage"
        ]

        grid = ctk.CTkFrame(
            card,
            fg_color="transparent"
        )

        grid.pack(
            fill="x",
            padx=20,
            pady=(0, 20)
        )

        grid.grid_columnconfigure(
            (0, 1, 2, 3),
            weight=1
        )

        for index, step in enumerate(steps):

            item = ctk.CTkFrame(
                grid,
                fg_color=CARD_ALT,
                corner_radius=15
            )

            item.grid(
                row=index // 4,
                column=index % 4,
                padx=5,
                pady=5,
                sticky="nsew"
            )

            ctk.CTkLabel(
                item,
                text=f"{index + 1:02}",
                text_color=PURPLE,
                font=("Segoe UI", 25, "bold")
            ).pack(
                anchor="w",
                padx=14,
                pady=(10, 0)
            )

            ctk.CTkLabel(
                item,
                text=step,
                text_color=WHITE,
                font=("Segoe UI", 13),
                wraplength=180,
                justify="left"
            ).pack(
                anchor="w",
                padx=14,
                pady=(5, 15)
            )


    # ======================================
    # PROJECT INFORMATION
    # ======================================

    def build_about(self):

        card = self.make_card(self.scroll)

        card.grid(
            row=8,
            column=0,
            sticky="ew",
            padx=18,
            pady=(8, 30)
        )

        self.heading(
            card,
            "About This Project",
            "Natural Language Processing meets Linear Algebra."
        )

        information = (
            "MATHEMATICAL MODE\n\n"

            "• Uses Binary Bag of Words.\n"
            "• Represents word presence using 1 and absence using 0.\n"
            "• Dot product counts common unique words.\n"
            "• Cosine similarity normalizes vector overlap.\n"
            "• Measures lexical similarity.\n\n"

            "LIMITATIONS\n\n"

            "• Does not understand synonyms.\n"
            "• Does not understand word order.\n"
            "• Does not reliably understand negation.\n"
            "• Does not understand contextual meaning.\n\n"

            "AI SEMANTIC MODE\n\n"

            "• Uses pretrained sentence embeddings.\n"
            "• Converts each sentence into a dense vector.\n"
            "• Captures aspects of sentence meaning.\n"
            "• Uses the same dot product and cosine formula.\n"
            "• Can recognize many synonyms and paraphrases.\n"
            "• May still make mistakes with context or negation.\n\n"

            "CORE FORMULA\n\n"

            "Cosine Similarity = "
            "(A · B) / (||A|| × ||B||)\n\n"

            "Note: Similarity is a comparison score, "
            "not a probability or guaranteed accuracy."
        )

        ctk.CTkLabel(
            card,
            text=information,
            text_color=MUTED,
            font=("Segoe UI", 14),
            justify="left",
            anchor="w"
        ).pack(
            fill="x",
            padx=26,
            pady=(0, 26)
        )


    # ======================================
    # MODE SELECTION
    # ======================================

    def change_mode(self, value):

        if value == "Mathematical":

            self.mode_description.configure(
                text=(
                    "Binary Bag of Words • "
                    "Word overlap • "
                    "Dot Product • "
                    "Cosine Similarity"
                ),
                text_color=CYAN
            )

        else:

            self.mode_description.configure(
                text=(
                    "AI Sentence Embeddings • "
                    "Contextual meaning • "
                    "Dot Product • "
                    "Cosine Similarity"
                ),
                text_color=PINK
            )

        self.status.configure(
            text="Mode changed. Compare again.",
            text_color=ORANGE
        )


    # ======================================
    # WORD COUNTS
    # ======================================

    def update_counts(self):

        text1 = self.input1.get(
            "1.0",
            "end-1c"
        )

        text2 = self.input2.get(
            "1.0",
            "end-1c"
        )

        self.count1.configure(
            text=(
                f"{len(text1.split())} words • "
                f"{len(text1)} characters"
            )
        )

        self.count2.configure(
            text=(
                f"{len(text2.split())} words • "
                f"{len(text2)} characters"
            )
        )


    # ======================================
    # EXAMPLE SENTENCES
    # ======================================

    def load_example(self):

        sentence1, sentence2 = self.examples[
            self.example_index
        ]

        self.example_index = (
            self.example_index + 1
        ) % len(self.examples)

        self.input1.delete("1.0", "end")

        self.input2.delete("1.0", "end")

        self.input1.insert("1.0", sentence1)

        self.input2.insert("1.0", sentence2)

        self.update_counts()


    # ======================================
    # CALCULATE SIMILARITY
    # ======================================

    def calculate(self):

        sentence1 = self.input1.get(
            "1.0",
            "end-1c"
        ).strip()

        sentence2 = self.input2.get(
            "1.0",
            "end-1c"
        ).strip()

        if not sentence1 or not sentence2:

            self.status.configure(
                text="Please enter both sentences.",
                text_color=RED
            )

            return

        selected = self.mode_selector.get()

        mode = (
            "mathematical"
            if selected == "Mathematical"
            else "ai"
        )

        self.request_id += 1

        request = self.request_id

        self.compare_button.configure(
            state="disabled",
            text="Calculating..."
        )

        if mode == "ai":

            message = (
                "Loading AI model and "
                "calculating embeddings... "
                "First use may take longer."
            )

        else:

            message = (
                "Calculating mathematical "
                "similarity..."
            )

        self.status.configure(
            text=message,
            text_color=CYAN
        )

        worker = threading.Thread(
            target=self.run_calculation,
            args=(
                request,
                sentence1,
                sentence2,
                mode
            ),
            daemon=True
        )

        worker.start()


    # ======================================
    # BACKGROUND CALCULATION
    # ======================================

    def run_calculation(
        self,
        request,
        sentence1,
        sentence2,
        mode
    ):

        try:

            result = compare_sentences(
                sentence1,
                sentence2,
                mode
            )

            self.result_queue.put(
                (request, result, None)
            )

        except Exception as error:

            self.result_queue.put(
                (request, None, str(error))
            )


    # ======================================
    # RECEIVE RESULTS SAFELY
    # ======================================

    def check_results(self):

        while not self.result_queue.empty():

            request, result, error = (
                self.result_queue.get()
            )

            if request != self.request_id:
                continue

            self.compare_button.configure(
                state="normal",
                text="Compare Sentences"
            )

            if error:

                self.status.configure(
                    text=f"Error: {error}",
                    text_color=RED
                )

            else:

                self.display_result(result)

                self.status.configure(
                    text=(
                        f"Comparison complete • "
                        f"{result['mode']}"
                    ),
                    text_color=GREEN
                )

        self.after(
            100,
            self.check_results
        )


    # ======================================
    # DISPLAY FINAL RESULT
    # ======================================

    def display_result(self, result):

        self.current_result = result

        percentage = result["percentage"]

        similarity = result["similarity"]

        self.score_label.configure(
            text=f"{percentage:.2f}%"
        )

        self.progress.set(
            max(0, min(1, similarity))
        )

        # Demonstration categories only
        if percentage >= 80:

            category = "High Similarity"

            color = GREEN

        elif percentage >= 50:

            category = "Moderate Similarity"

            color = ORANGE

        elif percentage > 0:

            category = "Low Similarity"

            color = RED

        elif percentage == 0:

            category = "No Similarity Score"

            color = RED

        else:

            category = "Negative Cosine Similarity"

            color = RED

        if result["mode"] == "Mathematical Similarity":

            category = category.replace(
                "Similarity",
                "Lexical Similarity"
            )

            description = (
                f"{len(result['shared_words'])} of "
                f"{len(result['vocabulary'])} "
                "unique vocabulary words appear "
                "in both sentences. This measures "
                "word overlap, not complete meaning."
            )

        else:

            category = category.replace(
                "Similarity",
                "Semantic Similarity"
            )

            description = (
                "The AI model compares sentence "
                "embeddings to estimate similarity "
                "in meaning. The score is model-dependent "
                "and is not a probability."
            )

        self.score_label.configure(
            text_color=color
        )

        self.category_label.configure(
            text=category,
            text_color=color
        )

        self.progress.configure(
            progress_color=color
        )

        self.result_description.configure(
            text=description
        )

        self.stat_dot.configure(
            text=f"{result['dot_product']:.4f}"
        )

        self.stat_mag1.configure(
            text=f"{result['magnitude1']:.4f}"
        )

        self.stat_mag2.configure(
            text=f"{result['magnitude2']:.4f}"
        )

        self.stat_dimensions.configure(
            text=str(result["dimensions"])
        )

        if "shared_words" in result:

            self.stat_shared.configure(
                text=str(
                    len(result["shared_words"])
                )
            )

        else:

            self.stat_shared.configure(
                text="N/A"
            )

        self.display_words(result)

        self.display_vectors(result)

        self.display_formula(result)


    # ======================================
    # WORD OUTPUT
    # ======================================

    def display_words(self, result):

        if result["mode"] == "Mathematical Similarity":

            text = (

                "SHARED WORDS\n"
                f"{', '.join(result['shared_words']) or 'None'}\n\n"

                "ONLY IN SENTENCE 1\n"
                f"{', '.join(result['only_sentence1']) or 'None'}\n\n"

                "ONLY IN SENTENCE 2\n"
                f"{', '.join(result['only_sentence2']) or 'None'}"
            )

        else:

            text = (

                "AI SEMANTIC MODE\n\n"

                "Word overlap is not used to calculate "
                "the AI similarity score.\n\n"

                "The model compares numerical "
                "representations of the complete sentences."
            )

        self.update_textbox(
            self.word_output,
            text
        )


    # ======================================
    # VECTOR OUTPUT
    # ======================================

    def display_vectors(self, result):

        if result["mode"] == "Mathematical Similarity":

            vocabulary = result["vocabulary"]

            vector1 = result["vector1"]

            vector2 = result["vector2"]

            text = (

                f"Tokens A: {result['words1']}\n\n"

                f"Tokens B: {result['words2']}\n\n"

                f"Vocabulary: {vocabulary}\n\n"

                f"Vector A: {vector1}\n\n"

                f"Vector B: {vector2}\n\n"

                f"Dimensions: {len(vocabulary)}\n\n"

                "BINARY VECTOR TABLE\n\n"

                f"{'WORD':<22}"
                f"{'A':<10}"
                f"{'B':<10}\n"

                + "-" * 42 + "\n"
            )

            for word, a, b in zip(
                vocabulary,
                vector1,
                vector2
            ):

                text += (
                    f"{word:<22}"
                    f"{a:<10}"
                    f"{b:<10}\n"
                )

        else:

            vector1 = result["vector1"]

            vector2 = result["vector2"]

            preview1 = [
                round(value, 4)
                for value in vector1[:12]
            ]

            preview2 = [
                round(value, 4)
                for value in vector2[:12]
            ]

            text = (

                f"Model: {result['model']}\n\n"

                f"Dimensions: {result['dimensions']}\n\n"

                "VECTOR A — FIRST 12 VALUES\n\n"

                f"{preview1}\n\n"

                "VECTOR B — FIRST 12 VALUES\n\n"

                f"{preview2}\n\n"

                "Dense embeddings contain numerical "
                "features learned by the AI model.\n\n"

                "Only the first 12 dimensions are "
                "displayed, but all dimensions are "
                "used in the calculation."
            )

        self.update_textbox(
            self.vector_output,
            text
        )


    # ======================================
    # FORMULA OUTPUT
    # ======================================

    def display_formula(self, result):

        dot = result["dot_product"]

        mag1 = result["magnitude1"]

        mag2 = result["magnitude2"]

        similarity = result["similarity"]

        percentage = result["percentage"]

        text = (

            "COSINE SIMILARITY FORMULA\n\n"

            "Similarity = (A · B) / (||A|| × ||B||)\n\n"

            "STEP 1 — DOT PRODUCT\n\n"

            "A · B = Sum of (Ai × Bi)\n\n"

            f"A · B = {dot:.6f}\n\n"

            "STEP 2 — VECTOR MAGNITUDES\n\n"

            "||A|| = √(a1² + a2² + ... + an²)\n"

            "||B|| = √(b1² + b2² + ... + bn²)\n\n"

            f"||A|| = {mag1:.6f}\n"

            f"||B|| = {mag2:.6f}\n\n"

            "STEP 3 — SUBSTITUTION\n\n"

            f"Similarity = {dot:.6f} / "

            f"({mag1:.6f} × {mag2:.6f})\n\n"

            f"Similarity = {similarity:.6f}\n\n"

            "STEP 4 — PERCENTAGE SCORE\n\n"

            f"{similarity:.6f} × 100\n\n"

            f"FINAL RESULT = {percentage:.2f}%\n\n"

            "Note: Calculations use full precision. "
            "Displayed values are rounded."
        )

        self.update_textbox(
            self.formula_output,
            text
        )


    # ======================================
    # CLEAR EVERYTHING
    # ======================================

    def clear_all(self):

        self.request_id += 1

        self.current_result = None

        self.input1.delete("1.0", "end")

        self.input2.delete("1.0", "end")

        self.update_counts()

        self.compare_button.configure(
            state="normal",
            text="Compare Sentences"
        )

        self.score_label.configure(
            text="—",
            text_color=GREEN
        )

        self.category_label.configure(
            text="Waiting for comparison",
            text_color=ORANGE
        )

        self.progress.set(0)

        self.result_description.configure(
            text="Your calculated result will appear here."
        )

        for stat in [

            self.stat_dot,
            self.stat_mag1,
            self.stat_mag2,
            self.stat_shared,
            self.stat_dimensions

        ]:

            stat.configure(text="—")

        self.update_textbox(
            self.word_output,
            "Word analysis will appear here."
        )

        self.update_textbox(
            self.vector_output,
            "Vector analysis will appear here."
        )

        self.update_textbox(
            self.formula_output,
            (
                "Cosine Similarity = "
                "(A · B) / (||A|| × ||B||)"
            )
        )

        self.status.configure(
            text="Ready to analyze.",
            text_color=MUTED
        )


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app = SimilarityApp()

    app.mainloop()