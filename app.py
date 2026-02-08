import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import streamlit as st
import warnings
warnings.filterwarnings("ignore")

# Add page config and styling
st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="wide"
)

# Add custom CSS for better UI
st.markdown("""
<style>
    .stButton > button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        padding: 10px 24px;
        border-radius: 5px;
        border: none;
        transition: all 0.3s;
    }
    .stButton > button:hover {
        background-color: #45a049;
        transform: scale(1.02);
    }
    .metric-card {
        padding: 15px;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 10px 0;
    }
    .success-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #d4edda;
        border-left: 5px solid #28a745;
        margin: 20px 0;
    }
    .error-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #f8d7da;
        border-left: 5px solid #dc3545;
        margin: 20px 0;
    }
</style>
""", unsafe_allow_html=True)

# Main title with emoji
st.title("🚢 Titanic Survival Prediction")
st.markdown("### Predict whether a passenger would survive the Titanic disaster")

# Add columns for layout
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    This application uses a Logistic Regression model trained on the Titanic dataset 
    to predict passenger survival based on their characteristics.
    """)

@st.cache_data
def model():
    df = pd.read_csv("Titanic-Dataset.csv")

    # Show data info in expander
    with st.sidebar.expander("📊 Dataset Info"):
        st.write(f"Total passengers: {len(df)}")
        st.write(f"Survival rate: {(df['Survived'].mean()*100):.1f}%")
        st.write(f"Features used: {len(df.columns)}")

    # Handle missing values
    df["Age"].fillna(df["Age"].median(), inplace=True)
    df["Embarked"].fillna("S", inplace=True)

    # Drop unnecessary columns
    df.drop(columns=["Name", "PassengerId", "Ticket", "Fare", "Cabin"], inplace=True)

    # Feature engineering
    df["Family"] = df["SibSp"] + df["Parch"]
    df.drop(columns=["SibSp", "Parch"], inplace=True)

    # Encode Sex
    df["Sex"] = np.where(df["Sex"] == "female", 1, 0)

    # Encode Embarked
    le = LabelEncoder()
    df["Embarked"] = le.fit_transform(df["Embarked"])

    # Age capping
    df["Age"] = np.where(df["Age"] > 54, 54, df["Age"])
    df["Age"] = np.where(df["Age"] < 2, 2, df["Age"])

    # Split data
    X = df.drop(columns=["Survived"])
    y = df["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    log = LogisticRegression(max_iter=1000)
    log.fit(X_train, y_train)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, log.predict(X_test))
    
    # Store accuracy in session state
    if 'accuracy' not in st.session_state:
        st.session_state.accuracy = accuracy
    
    return log, accuracy

# Load model with progress
with st.spinner("Loading model..."):
    log, accuracy = model()

# Sidebar with enhanced UI
with st.sidebar:
    st.header("👤 Enter Passenger Information")
    
    # Add visual indicators for each input
    pclass = st.selectbox("Passenger Class", [1, 2, 3], 
                         help="1 = First Class, 2 = Second Class, 3 = Third Class")
    
    # Show class indicator
    class_color = {1: "🟡", 2: "⚪", 3: "🟤"}
    st.caption(f"{class_color[pclass]} Class {pclass}")
    
    sex = st.selectbox("Gender", ["Male", "Female"])
    age = st.slider("Age", 2, 54, 21)
    
    # Age indicator
    if age < 18:
        age_group = "👶 Child"
    elif age < 30:
        age_group = "👨‍🎓 Young Adult"
    elif age < 50:
        age_group = "👨‍💼 Adult"
    else:
        age_group = "👴 Senior"
    st.caption(f"{age_group}")
    
    family = st.number_input("Family Members", 0, 10, 1, 
                           help="Siblings/Spouses + Parents/Children")
    embarked = st.selectbox("Embarked", ["S", "C", "Q"],
                          help="Port of Embarkation: S = Southampton, C = Cherbourg, Q = Queenstown")
    
    # Add a separator
    st.markdown("---")
    
    # Model accuracy display
    st.markdown("### 📈 Model Performance")
    st.metric("Model Accuracy", f"{st.session_state.accuracy*100:.1f}%")
    
    # Feature importance note
    with st.expander("ℹ️ About Features"):
        st.write("""
        **Important Factors:**
        - Gender (Females had higher survival rate)
        - Passenger Class (Higher class = Better chance)
        - Age (Children were prioritized)
        - Family Size (Large families had different outcomes)
        """)

# Display passenger summary
with col2:
    st.markdown("### Passenger Summary")
    st.markdown(f"""
    <div class="metric-card">
    <b>Class:</b> {pclass}<br>
    <b>Gender:</b> {sex}<br>
    <b>Age:</b> {age}<br>
    <b>Family:</b> {family} members<br>
    <b>Embarked:</b> {embarked}
    </div>
    """, unsafe_allow_html=True)

# Encode inputs (same as original)
sex_encoded = 1 if sex == "Female" else 0
embarked_map = {"C": 0, "Q": 1, "S": 2}
embarked_encoded = embarked_map[embarked]

input_data = np.array([[pclass, sex_encoded, age, family, embarked_encoded]])

# Prediction section
st.markdown("---")
col3, col4 = st.columns(2)

with col3:
    if st.button("🔮 Predict Survival", type="primary"):
        with st.spinner("Making prediction..."):
            prediction = log.predict(input_data)
            probability = log.predict_proba(input_data)[0]
            
            # Enhanced prediction display
            if prediction[0] == 1:
                st.markdown(f"""
                <div class="success-box">
                <h3>✅ Passenger Survived</h3>
                <p>Survival Probability: <b>{probability[1]*100:.1f}%</b></p>
                <p><small>The passenger has a high chance of survival based on their characteristics.</small></p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="error-box">
                <h3>❌ Passenger Did Not Survive</h3>
                <p>Survival Probability: <b>{probability[1]*100:.1f}%</b></p>
                <p><small>The passenger has a low chance of survival based on their characteristics.</small></p>
                </div>
                """, unsafe_allow_html=True)
            
            # Add probability visualization
            with col4:
                st.markdown("### Probability Distribution")
                
                # Create a simple bar chart
                fig, ax = plt.subplots(figsize=(8, 4))
                bars = ax.bar(["Did Not Survive", "Survived"], 
                            [probability[0]*100, probability[1]*100],
                            color=['#dc3545', '#28a745'])
                ax.set_ylabel('Probability (%)')
                ax.set_ylim(0, 100)
                
                # Add value labels on bars
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                           f'{height:.1f}%', ha='center', va='bottom')
                
                plt.tight_layout()
                st.pyplot(fig)
                
            # Add historical context
            st.markdown("---")
            st.markdown("#### 📚 Historical Context")
            
            context_info = []
            if sex == "Female":
                context_info.append("• Women had priority during evacuation")
            if pclass == 1:
                context_info.append("• First-class passengers had better access to lifeboats")
            if age < 16:
                context_info.append("• Children were given priority in lifeboats")
            if family > 0:
                context_info.append("• Family groups often stayed together")
            
            if context_info:
                for info in context_info:
                    st.write(info)
            
            # Add reset button
            if st.button("🔄 Make Another Prediction"):
                st.rerun()

# Add footer
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #666; font-size: 0.9em;">
    <p>🚢 Titanic Survival Prediction | Built with Streamlit & Scikit-learn</p>
    <p><em>Note: This is a predictive model based on historical patterns.</em></p>
    </div>
    """,
    unsafe_allow_html=True
)