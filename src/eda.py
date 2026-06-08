import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def setup_style():
    """
    Sets up a custom clean design style for plotting.
    """
    sns.set_theme(style="whitegrid")
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['axes.labelsize'] = 14
    plt.rcParams['xtick.labelsize'] = 12
    plt.rcParams['ytick.labelsize'] = 12

def plot_churn_distribution(df, output_dir):
    """
    Plots the target variable distribution.
    """
    plt.figure(figsize=(7, 6))
    churn_counts = df['Churn'].value_counts()
    
    # Elegant color palette: Sleek Teal vs Vibrant Crimson
    colors = ['#2E86C1', '#EC7063']
    
    plt.pie(churn_counts, labels=['Retained (No)', 'Churned (Yes)'], 
            autopct='%1.1f%%', startangle=90, colors=colors,
            explode=(0, 0.1), shadow=True, textprops={'fontsize': 13, 'weight': 'bold'})
    plt.title("Customer Churn Distribution", fontsize=16, weight='bold', pad=20)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, "churn_distribution.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved: {save_path}")

def plot_categorical_vs_churn(df, col, title, output_dir, filename):
    """
    Helper to plot grouped bar charts for categorical columns vs Churn.
    """
    plt.figure(figsize=(10, 6))
    
    # Calculate percentages for clearer visual insights
    temp_df = df.groupby([col, 'Churn']).size().reset_index(name='count')
    total_map = df.groupby(col).size().to_dict()
    temp_df['percentage'] = temp_df.apply(lambda r: (r['count'] / total_map[r[col]]) * 100, axis=1)
    
    colors = ['#2E86C1', '#EC7063']
    ax = sns.barplot(data=temp_df, x=col, y='percentage', hue='Churn', palette=colors)
    
    # Annotate bars with percent values
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(f'{height:.1f}%',
                        (p.get_x() + p.get_width() / 2., height),
                        ha='center', va='bottom',
                        fontsize=11, color='black',
                        xytext=(0, 3),
                        textcoords='offset points')
            
    plt.title(title, fontsize=16, weight='bold', pad=15)
    plt.xlabel(col, fontsize=14)
    plt.ylabel("Percentage of Customers (%)", fontsize=14)
    plt.legend(title='Churn', labels=['No', 'Yes'], loc='upper right')
    plt.ylim(0, 105)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved: {save_path}")

def plot_numeric_vs_churn(df, col, title, output_dir, filename):
    """
    Plots KDE distributions for numeric variables vs Churn.
    """
    plt.figure(figsize=(10, 6))
    
    colors = ['#2E86C1', '#EC7063']
    sns.kdeplot(data=df[df['Churn'] == 'No'][col], label='Retained (No)', shade=True, color=colors[0], alpha=0.5)
    sns.kdeplot(data=df[df['Churn'] == 'Yes'][col], label='Churned (Yes)', shade=True, color=colors[1], alpha=0.5)
    
    plt.title(title, fontsize=16, weight='bold', pad=15)
    plt.xlabel(col, fontsize=14)
    plt.ylabel("Density", fontsize=14)
    plt.legend(title='Churn', loc='upper right')
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved: {save_path}")

def plot_demographics(df, output_dir):
    """
    Analyzes multiple demographics variables vs Churn in a grid.
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    colors = ['#2E86C1', '#EC7063']
    
    demographics = ['gender', 'SeniorCitizen', 'Partner', 'Dependents']
    titles = ['Gender vs Churn', 'Senior Citizen vs Churn (1 = Yes)', 'Partner status vs Churn', 'Dependents vs Churn']
    
    for idx, col in enumerate(demographics):
        row = idx // 2
        c = idx % 2
        
        temp_df = df.groupby([col, 'Churn']).size().reset_index(name='count')
        total_map = df.groupby(col).size().to_dict()
        temp_df['percentage'] = temp_df.apply(lambda r: (r['count'] / total_map[r[col]]) * 100, axis=1)
        
        ax = sns.barplot(data=temp_df, x=col, y='percentage', hue='Churn', palette=colors, ax=axes[row, c])
        
        # Add labels
        for p in ax.patches:
            height = p.get_height()
            if height > 0:
                ax.annotate(f'{height:.1f}%',
                            (p.get_x() + p.get_width() / 2., height),
                            ha='center', va='bottom',
                            fontsize=10, xytext=(0, 2),
                            textcoords='offset points')
                
        axes[row, c].set_title(titles[idx], fontsize=14, weight='bold')
        axes[row, c].set_ylabel("Percentage (%)")
        axes[row, c].set_xlabel(col)
        axes[row, c].legend(title='Churn', labels=['No', 'Yes'])
        axes[row, c].set_ylim(0, 105)
        
    plt.suptitle("Demographic Attributes vs Churn", fontsize=18, weight='bold', y=0.98)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, "demographics_vs_churn.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved: {save_path}")

def plot_correlation_matrix(df, output_dir):
    """
    Plots correlation matrix heatmap of encoded features.
    """
    plt.figure(figsize=(12, 10))
    
    # Create copy and map categories for simple correlation
    df_numeric = df.copy()
    binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
    for col in binary_cols:
        if col in df_numeric.columns:
            df_numeric[col] = df_numeric[col].map({'Yes': 1, 'No': 0})
            
    if 'gender' in df_numeric.columns:
        df_numeric['gender'] = df_numeric['gender'].map({'Female': 1, 'Male': 0})
        
    # Convert TotalCharges
    df_numeric['TotalCharges'] = pd.to_numeric(df_numeric['TotalCharges'].replace(r'^\s*$', np.nan, regex=True), errors='coerce').fillna(0.0)
    
    # Drop non-numeric
    df_numeric = df_numeric.select_dtypes(include=[np.number])
    
    corr = df_numeric.corr()
    
    # Beautiful Diverging Heatmap
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1, linewidths=0.5)
    plt.title("Correlation Matrix of Numeric/Binary Features", fontsize=16, weight='bold', pad=15)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, "correlation_matrix.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved: {save_path}")

def generate_all_plots(df, output_dir):
    """
    Generates all requested EDA plots and saves them in the output directory.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    setup_style()
    
    plot_churn_distribution(df, output_dir)
    plot_categorical_vs_churn(df, 'Contract', "Contract Type vs Churn Percentage", output_dir, "contract_vs_churn.png")
    plot_categorical_vs_churn(df, 'InternetService', "Internet Service Type vs Churn Percentage", output_dir, "internet_service_vs_churn.png")
    plot_categorical_vs_churn(df, 'PaymentMethod', "Payment Method vs Churn Percentage", output_dir, "payment_method_vs_churn.png")
    plot_numeric_vs_churn(df, 'MonthlyCharges', "Monthly Charges Distribution by Churn", output_dir, "monthly_charges_vs_churn.png")
    plot_numeric_vs_churn(df, 'tenure', "Tenure Distribution by Churn", output_dir, "tenure_vs_churn.png")
    plot_demographics(df, output_dir)
    plot_correlation_matrix(df, output_dir)
    print("=== All EDA Plots Saved Successfully ===")
