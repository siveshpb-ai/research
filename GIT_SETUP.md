# 🔧 Git Setup Guide for AgriCLIP-CNN

This guide will help you set up Git and push your AgriCLIP-CNN research project to GitHub.

## 📋 Prerequisites

- Windows 10/11
- Internet connection
- GitHub account (create one at https://github.com if you don't have one)

## 🚀 Quick Setup (Recommended)

### Step 1: Install Git

1. **Download Git for Windows**
   - Go to: https://git-scm.com/download/win
   - Click "Click here to download"
   - Run the installer with default settings
   - Restart your terminal after installation

2. **Verify Installation**
   ```cmd
   git --version
   ```
   You should see something like: `git version 2.40.0.windows.1`

### Step 2: Configure Git

```cmd
# Set your name
git config --global user.name "Your Name"

# Set your email
git config --global user.email "your.email@example.com"
```

### Step 3: Run the Setup Script

```cmd
# Run the automated setup script
setup_git.bat
```

The script will:
- Check if Git is installed
- Initialize the repository
- Add all files
- Create initial commit
- Ask for your GitHub details
- Push to GitHub

## 🔧 Manual Setup

If you prefer to do it manually:

### Step 1: Initialize Git Repository

```cmd
# Navigate to your project directory
cd C:\Users\gpu.arl\Desktop\siv

# Initialize Git repository
git init
```

### Step 2: Add Files to Git

```cmd
# Add all files
git add .

# Check what's staged
git status
```

### Step 3: Create Initial Commit

```cmd
# Create commit
git commit -m "Initial commit: AgriCLIP-CNN research project with deployment configuration"
```

### Step 4: Create GitHub Repository

1. Go to https://github.com
2. Click "New repository" (green button)
3. Fill in:
   - **Repository name**: `agriclip-cnn-research` (or your preferred name)
   - **Description**: `AgriCLIP-CNN: A Novel Fusion Architecture for Plant Disease Detection`
   - **Visibility**: Public or Private
   - **Don't** initialize with README (you already have one)
4. Click "Create repository"

### Step 5: Connect to GitHub

```cmd
# Add remote (replace YOUR_USERNAME and REPO_NAME)
git remote add origin https://github.com/YOUR_USERNAME/REPO_NAME.git

# Verify remote
git remote -v
```

### Step 6: Push to GitHub

```cmd
# Push to GitHub
git push -u origin main
```

## 🔐 Authentication

### Option 1: Personal Access Token (Recommended)

1. Go to GitHub Settings → Developer settings → Personal access tokens
2. Click "Generate new token (classic)"
3. Select scopes: `repo`, `workflow`
4. Copy the token
5. Use the token as your password when prompted

### Option 2: GitHub CLI

```cmd
# Install GitHub CLI
winget install GitHub.cli

# Login
gh auth login
```

### Option 3: SSH Keys

```cmd
# Generate SSH key
ssh-keygen -t ed25519 -C "your.email@example.com"

# Add to SSH agent
ssh-add ~/.ssh/id_ed25519

# Copy public key and add to GitHub
cat ~/.ssh/id_ed25519.pub
```

## 📁 Repository Structure

Your repository will include:

```
agriclip-cnn-research/
├── src/                    # Source code
│   ├── data/              # Data loading and preprocessing
│   ├── models/             # Model architectures
│   └── training/           # Training framework
├── configs/                # Configuration files
├── experiments/            # Training results
├── data/                   # Dataset directories
├── dashboard.py           # Streamlit dashboard
├── train.py               # Training script
├── requirements.txt       # Python dependencies
├── Dockerfile             # Container configuration
├── docker-compose.yml     # Multi-container setup
├── deploy.bat             # Windows deployment script
├── quick_deploy.bat       # Simple deployment
├── setup_git.bat          # Git setup script
├── README.md              # Project documentation
├── DEPLOYMENT.md          # Deployment guide
└── .gitignore             # Git ignore rules
```

## 🎯 Repository Features

### Research Components
- **AgriCLIP-CNN Architecture**: Novel fusion of CLIP and CNN
- **6 Trained Models**: ResNet50, EfficientNet, SimpleCNN, CLIP variants, AgriCLIP-CNN
- **Comprehensive Evaluation**: PlantVillage and PlantDoc datasets
- **Performance Analysis**: Advanced visualizations and gap analysis

### Deployment Ready
- **Docker Support**: Containerized deployment
- **Cloud Deployment**: Heroku, AWS, GCP, Azure
- **Local Deployment**: Simple scripts for Windows
- **Documentation**: Complete setup and usage guides

### Research Dashboard
- **Interactive Visualizations**: Radar charts, performance analysis
- **Model Testing**: Upload and test your own images
- **Performance Gap Analysis**: Real-world vs lab conditions
- **Research Insights**: Statistical analysis and findings

## 🔧 Troubleshooting

### Common Issues

1. **Git not found**
   ```cmd
   # Reinstall Git and restart terminal
   # Or add Git to PATH manually
   ```

2. **Authentication failed**
   ```cmd
   # Use Personal Access Token instead of password
   # Or set up SSH keys
   ```

3. **Repository not found**
   ```cmd
   # Create repository on GitHub first
   # Check repository name and username
   ```

4. **Push rejected**
   ```cmd
   # Repository might have existing content
   git pull origin main --allow-unrelated-histories
   git push origin main
   ```

### Git Configuration

```cmd
# Check current configuration
git config --list

# Set default branch name
git config --global init.defaultBranch main

# Set default editor
git config --global core.editor "notepad"
```

## 📊 Repository Statistics

Your repository will showcase:
- **Research Quality**: Professional ML implementation
- **Deployment Ready**: Production-grade configuration
- **Documentation**: Comprehensive guides and examples
- **Visualizations**: Interactive research dashboard
- **Reproducibility**: Complete training pipeline

## 🎉 Success Indicators

Your Git setup is successful when:
- ✅ Git repository initialized
- ✅ All files committed
- ✅ GitHub remote added
- ✅ Code pushed to GitHub
- ✅ Repository accessible online
- ✅ README displays correctly

## 📝 Next Steps

After pushing to GitHub:

1. **Add Repository Description**
   - Go to your repository on GitHub
   - Click "About" section
   - Add description and topics

2. **Set Up GitHub Pages** (Optional)
   - Go to Settings → Pages
   - Select source branch
   - Enable GitHub Pages

3. **Add Collaborators** (Optional)
   - Go to Settings → Collaborators
   - Add team members

4. **Share Your Research**
   - Share repository link
   - Add to research portfolio
   - Cite in publications

## 🔗 Useful Links

- **Git Download**: https://git-scm.com/download/win
- **GitHub**: https://github.com
- **Git Documentation**: https://git-scm.com/doc
- **GitHub Guides**: https://guides.github.com

## 📞 Support

If you encounter issues:
1. Check the troubleshooting section
2. Review Git documentation
3. Check GitHub status: https://www.githubstatus.com
4. Contact GitHub support

**Your AgriCLIP-CNN research project will be ready to share with the world! 🚀**
