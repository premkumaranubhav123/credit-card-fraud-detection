# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

# Set page configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection System",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data
def load_data():
    """Load and sample the dataset"""
    df = pd.read_csv('credit card fraud.csv')
    return df.sample(frac=0.1, random_state=48)

def main():
    st.title('💰 Advanced Credit Card Fraud Detection')
    st.markdown("""
    This application detects fraudulent credit card transactions using machine learning.
    """)
    
    # Load and display data info
    with st.spinner('Loading data...'):
        df = load_data()
    
    st.write("### Dataset Overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Transactions", len(df))
    col2.metric("Fraud Cases", len(df[df.Class == 1]))
    col3.metric("Fraud Percentage", f"{(len(df[df.Class == 1])/len(df))*100:.4f}%")
    
    # Sidebar controls
    with st.sidebar:
        st.header("Model Configuration")
        test_size = st.slider("Test Set Size", 0.1, 0.5, 0.3, help="Percentage of data to use for testing")
        threshold = st.slider("Fraud Threshold", 0.01, 0.99, 0.5, help="Adjust sensitivity for fraud detection")
        show_raw_data = st.checkbox("Show raw data sample")
    
    if show_raw_data:
        st.write("### Data Sample")
        st.dataframe(df.head(100))
    
    # Prepare data with stratified split
    X = df.drop('Class', axis=1)
    y = df['Class']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=42, 
        stratify=y
    )
    
    # Validate test set
    if y_test.sum() == 0:
        st.error("""
        ⚠️ Test set contains no fraud cases! 
        Try adjusting the test size or using a different random state.
        """)
        st.stop()
    
    # Model training section
    with st.spinner('Training model...'):
        model = ExtraTreesClassifier(
            random_state=42,
            class_weight='balanced',
            n_estimators=150,
            max_depth=10
        )
        model.fit(X_train, y_train)
    
    # Model evaluation
    st.write("## Model Performance")
    
    # Get predictions with threshold
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    
    # Display metrics in columns
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("### Classification Metrics")
        report = classification_report(y_test, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(
            report_df.style.format({
                'precision': '{:.2f}',
                'recall': '{:.2f}',
                'f1-score': '{:.2f}',
                'support': '{:.0f}'
            }),
            height=300
        )
    
    with col2:
        st.write("### Confusion Matrix")
        fig, ax = plt.subplots(figsize=(6, 4))
        ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred,
            display_labels=['Valid', 'Fraud'],
            cmap='Blues',
            ax=ax
        )
        st.pyplot(fig)
    
    # Feature importance visualization
    st.write("### Feature Importance")
    importances = model.feature_importances_
    features = X.columns
    importance_df = pd.DataFrame({'Feature': features, 'Importance': importances})
    importance_df = importance_df.sort_values('Importance', ascending=False)
    
    # Show top 20 features
    st.bar_chart(importance_df.set_index('Feature').head(20))
    
    # Detailed feature importance table
    with st.expander("View all feature importances"):
        st.dataframe(importance_df.style.format({'Importance': '{:.4f}'}))

if __name__ == '__main__':
    main()