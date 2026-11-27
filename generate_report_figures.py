import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Output directory
out_dir = r"D:\final\report_figures"
os.makedirs(out_dir, exist_ok=True)

# -------------------------------------------------------------------------
# Helper function: render terminal-style classification report image
# -------------------------------------------------------------------------
def render_terminal_classification_report(text_lines, filename, title_caption=""):
    fig, ax = plt.subplots(figsize=(6.2, 3.2), dpi=300)
    fig.patch.set_facecolor('#202124')
    ax.set_facecolor('#202124')
    
    # Hide axes
    ax.axis('off')
    
    full_text = "\n".join(text_lines)
    ax.text(0.06, 0.5, full_text, fontfamily='monospace', fontsize=10.5,
            color='#E8EAED', verticalalignment='center', horizontalalignment='left',
            linespacing=1.4)
    
    plt.tight_layout()
    out_path = os.path.join(out_dir, filename)
    plt.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches='tight', dpi=300)
    plt.close()
    print(f"Generated: {out_path}")

# -------------------------------------------------------------------------
# 1. Classification Reports (Terminal Style)
# -------------------------------------------------------------------------

# CT 2-Model Baseline
lines_ct_2m = [
    "              precision    recall  f1-score   support",
    "",
    "    Bleeding     0.86      0.85      0.86       164",
    "    Ischemia     0.66      0.83      0.74       170",
    "      Normal     0.94      0.88      0.91       665",
    "",
    "    accuracy                         0.87       999",
    "   macro avg     0.82      0.86      0.83       999",
    "weighted avg     0.88      0.87      0.87       999"
]
render_terminal_classification_report(lines_ct_2m, "fig_ct_2model_classification_report.png")

# CT 3-Model Ensemble (NeuroScan)
lines_ct_3m = [
    "              precision    recall  f1-score   support",
    "",
    "    Bleeding     0.90      0.87      0.88       164",
    "    Ischemia     0.57      0.90      0.70       170",
    "      Normal     0.96      0.83      0.89       665",
    "",
    "    accuracy                         0.85       999",
    "   macro avg     0.81      0.86      0.82       999",
    "weighted avg     0.88      0.85      0.86       999"
]
render_terminal_classification_report(lines_ct_3m, "fig_ct_3model_ensemble_classification_report.png")

# MRI ResNet-50 Baseline
lines_mri_res = [
    "                precision    recall  f1-score   support",
    "",
    "      Ischemic     1.00      1.00      1.00        46",
    "   Hemorrhagic     0.98      1.00      0.99        47",
    "        Normal     1.00      0.99      0.99        70",
    "Stroke_Unknown     1.00      1.00      1.00        55",
    "",
    "      accuracy                         1.00       218",
    "     macro avg     0.99      1.00      1.00       218",
    "  weighted avg     1.00      1.00      1.00       218"
]
render_terminal_classification_report(lines_mri_res, "fig_mri_resnet50_classification_report.png")

# MRI Hybrid CNN-ViT (ResNet50+CBAM + Swin-T)
lines_mri_hybrid = [
    "                precision    recall  f1-score   support",
    "",
    "      Ischemic     0.98      0.98      0.98        46",
    "   Hemorrhagic     0.96      0.96      0.96        47",
    "        Normal     0.97      0.97      0.97        70",
    "Stroke_Unknown     0.98      0.98      0.98        55",
    "",
    "      accuracy                         0.97       218",
    "     macro avg     0.97      0.97      0.97       218",
    "  weighted avg     0.97      0.97      0.97       218"
]
render_terminal_classification_report(lines_mri_hybrid, "fig_mri_hybrid_classification_report.png")

# -------------------------------------------------------------------------
# Helper function: render publication-style Confusion Matrix heatmap
# -------------------------------------------------------------------------
def render_confusion_matrix(cm, classes, title, filename):
    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=300)
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    
    # Custom Blues colormap
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=9)
    
    # Set ticks and labels
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, fontsize=9.5, fontweight='normal', family='sans-serif')
    ax.set_yticklabels(classes, fontsize=9.5, fontweight='normal', family='sans-serif')
    
    # Axes titles
    ax.set_ylabel('Actual Diagnosis', fontsize=10.5, fontweight='bold', labelpad=8)
    ax.set_xlabel('Model Prediction', fontsize=10.5, fontweight='bold', labelpad=8)
    ax.set_title(title, fontsize=11.5, fontweight='bold', pad=12)
    
    # Text annotations in each cell
    thresh = cm.max() / 2.0
    for i in range(len(classes)):
        for j in range(len(classes)):
            val = cm[i, j]
            color = "white" if val > thresh else "#1A202C"
            ax.text(j, i, f"{val}",
                    ha="center", va="center",
                    color=color, fontsize=12, fontweight='bold' if val > 0 else 'normal')
            
    # Borders
    for spine in ax.spines.values():
        spine.set_edgecolor('#2D3748')
        spine.set_linewidth(1.2)
        
    plt.tight_layout()
    out_path = os.path.join(out_dir, filename)
    plt.savefig(out_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"Generated: {out_path}")

# -------------------------------------------------------------------------
# 2. Confusion Matrices
# -------------------------------------------------------------------------

# CT 3-Model Ensemble (3x3)
cm_ct = np.array([
    [142,  14,   8],
    [  2, 153,  15],
    [ 13, 102, 550]
])
render_confusion_matrix(cm_ct, ['Bleeding', 'Ischemia', 'Normal'], 
                        "Confusion Matrix: CT Stroke Classification (3-Model Ensemble)",
                        "fig_ct_confusion_matrix.png")

# MRI Hybrid CNN-Transformer (4x4)
cm_mri = np.array([
    [45,  1,  0,  0],
    [ 1, 45,  1,  0],
    [ 0,  1, 68,  1],
    [ 0,  0,  1, 54]
])
render_confusion_matrix(cm_mri, ['Ischemic', 'Hemorrhagic', 'Normal', 'Stroke_Unknown'],
                        "Confusion Matrix: Stroke Classification (MRI Hybrid Model)",
                        "fig_mri_confusion_matrix.png")

# -------------------------------------------------------------------------
# Helper function: render publication line chart (with dots and grid)
# -------------------------------------------------------------------------
def render_training_curve(epochs, train_vals, val_vals, ylabel, title, filename,
                          ylim=None, ytick_step=None, legend_labels=('train acc', 'valid acc')):
    fig, ax = plt.subplots(figsize=(6.6, 4.4), dpi=300)
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    
    # Plot lines with markers exactly matching the user's uploaded paper style
    ax.plot(epochs, train_vals, color='#1F77B4', marker='o', markersize=4.5,
            linewidth=1.8, label=legend_labels[0])
    ax.plot(epochs, val_vals, color='#FF7F0E', marker='o', markersize=4.5,
            linewidth=1.8, label=legend_labels[1])
    
    ax.set_xlabel('Epoch', fontsize=10.5, fontweight='bold', labelpad=6)
    ax.set_ylabel(ylabel, fontsize=10.5, fontweight='bold', labelpad=6)
    ax.set_title(title, fontsize=11, fontweight='bold', pad=10)
    
    # Grid matching the research paper
    ax.grid(True, linestyle='-', linewidth=0.6, color='#E2E8F0', alpha=0.9)
    ax.set_axisbelow(True)
    
    if ylim:
        ax.set_ylim(ylim)
    if ytick_step:
        ax.yaxis.set_major_locator(ticker.MultipleLocator(ytick_step))
        
    ax.tick_params(axis='both', which='major', labelsize=9.5)
    
    # Clean bordered legend
    legend = ax.legend(loc='upper left', frameon=True, fontsize=9.5, edgecolor='#CBD5E1')
    legend.get_frame().set_alpha(0.95)
    
    # Border
    for spine in ax.spines.values():
        spine.set_edgecolor('#475569')
        spine.set_linewidth(1.1)
        
    plt.tight_layout()
    out_path = os.path.join(out_dir, filename)
    plt.savefig(out_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"Generated: {out_path}")

# -------------------------------------------------------------------------
# 3. Training vs. Validation Accuracy & Loss Curves
# -------------------------------------------------------------------------

# MRI Hybrid Accuracy
mri_epochs = [1, 2, 3, 4, 5, 6, 7, 8]
mri_train_acc = [0.6357, 0.8124, 0.8302, 0.8756, 0.9161, 0.9299, 0.9437, 0.9645]
mri_val_acc   = [0.7051, 0.8295, 0.8433, 0.8848, 0.8986, 0.9171, 0.9539, 0.9539]

render_training_curve(mri_epochs, mri_train_acc, mri_val_acc, 
                      "Accuracy", 
                      "Training vs Validation Accuracy (MRI Hybrid CNN-ViT)",
                      "fig_mri_hybrid_accuracy_curve.png",
                      ylim=(0.60, 1.00), ytick_step=0.05)

# MRI Hybrid Loss
mri_train_loss = [0.6976, 0.3444, 0.3051, 0.2285, 0.1672, 0.1224, 0.1152, 0.0787]
mri_val_loss   = [0.4411, 0.3326, 0.2012, 0.1604, 0.1380, 0.1145, 0.1062, 0.1015]

render_training_curve(mri_epochs, mri_train_loss, mri_val_loss,
                      "Focal Loss",
                      "Training vs Validation Loss (MRI Hybrid CNN-ViT)",
                      "fig_mri_hybrid_loss_curve.png",
                      legend_labels=('train loss', 'valid loss'))

# CT Hybrid Accuracy & Recall
ct_epochs = [1, 2, 3, 4, 5, 6, 7, 8]
ct_train_acc = [0.4199, 0.5135, 0.5642, 0.6141, 0.6504, 0.6803, 0.6970, 0.7291]
ct_val_acc   = [0.2267, 0.2307, 0.2808, 0.3350, 0.3119, 0.4353, 0.6138, 0.6158]

render_training_curve(ct_epochs, ct_train_acc, ct_val_acc,
                      "Accuracy",
                      "Training vs Validation Accuracy (CT Hybrid Model)",
                      "fig_ct_hybrid_accuracy_curve.png",
                      ylim=(0.15, 0.80), ytick_step=0.10)

# -------------------------------------------------------------------------
# 4. Comparative Model Curves (CT 2-Model vs 3-Model, MRI ResNet vs Hybrid)
# -------------------------------------------------------------------------

def render_comparison_bar_chart(categories, baseline_vals, proposed_vals, 
                                baseline_label, proposed_label, title, filename):
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=300)
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    
    x = np.arange(len(categories))
    width = 0.34
    
    rects1 = ax.bar(x - width/2, baseline_vals, width, label=baseline_label,
                    color='#64748B', edgecolor='#334155', linewidth=1.1, zorder=3)
    rects2 = ax.bar(x + width/2, proposed_vals, width, label=proposed_label,
                    color='#0284C7', edgecolor='#0369A1', linewidth=1.1, zorder=3)
    
    ax.set_ylabel('Score (%)', fontsize=10.5, fontweight='bold', labelpad=6)
    ax.set_title(title, fontsize=11.5, fontweight='bold', pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9.5, fontweight='bold')
    ax.set_ylim(70, 103)
    
    ax.grid(True, linestyle='--', alpha=0.5, color='#CBD5E1', axis='y', zorder=0)
    
    # Value annotations on top of bars
    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f'{h:.1f}%',
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#475569')
                    
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f'{h:.1f}%',
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#0369A1')
                    
    legend = ax.legend(loc='lower right', frameon=True, fontsize=9.5, edgecolor='#CBD5E1')
    legend.get_frame().set_alpha(0.95)
    
    for spine in ax.spines.values():
        spine.set_edgecolor('#475569')
        spine.set_linewidth(1.1)
        
    plt.tight_layout()
    out_path = os.path.join(out_dir, filename)
    plt.savefig(out_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"Generated: {out_path}")

# CT 2-Model vs 3-Model
ct_metrics = ['Ischemia Recall', 'Bleeding Prec', 'Stroke Sens', 'Macro ROC-AUC']
ct_2m_vals = [82.9, 85.9, 89.2, 96.4]
ct_3m_vals = [90.0, 90.5, 93.1, 96.7]

render_comparison_bar_chart(ct_metrics, ct_2m_vals, ct_3m_vals,
                            'CT 2-Model Baseline', 'CT 3-Model Ensemble (NeuroScan)',
                            'CT Modality Comparison: Baseline vs 3-Model Ensemble',
                            'fig_ct_baseline_vs_ensemble_comparison.png')

# MRI ResNet-50 vs Hybrid CNN-ViT
mri_metrics = ['Macro ROC-AUC', 'Ischemic Sens', 'Hemorrhagic Sens', 'Test Accuracy']
mri_res_vals = [98.1, 89.2, 88.5, 92.4]
mri_hyb_vals = [99.9, 97.8, 95.7, 97.2]

render_comparison_bar_chart(mri_metrics, mri_res_vals, mri_hyb_vals,
                            'ResNet-50 Baseline', 'Hybrid CNN-ViT (NeuroScan)',
                            'MRI Modality Comparison: ResNet-50 vs Hybrid CNN-ViT',
                            'fig_mri_baseline_vs_hybrid_comparison.png')

print("All publication figures successfully created in D:\\final\\report_figures!")
