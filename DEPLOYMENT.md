# 🌱 AgriCLIP-CNN Deployment Guide

This guide provides comprehensive instructions for deploying the AgriCLIP-CNN research project to various platforms.

## 📋 Prerequisites

- Python 3.8+ installed
- Git installed
- Docker and Docker Compose (for containerized deployment)
- Cloud platform accounts (for cloud deployment)

## 🚀 Quick Start

### Option 1: Docker Deployment (Recommended)

```bash
# Make the deployment script executable
chmod +x deploy.sh

# Run the deployment script
./deploy.sh
```

Choose option 1 for Docker deployment.

### Option 2: Manual Docker Deployment

```bash
# Build and run with Docker Compose
docker-compose up --build -d

# Access the dashboard
open http://localhost:8501
```

### Option 3: Local Deployment

```bash
# Install dependencies
pip install -r requirements.txt

# Set environment variable
export TF_ENABLE_ONEDNN_OPTS=0

# Run the dashboard
streamlit run dashboard.py --server.port=8501 --server.address=0.0.0.0
```

## ☁️ Cloud Deployment Options

### Heroku Deployment

1. **Install Heroku CLI**
   ```bash
   # macOS
   brew install heroku/brew/heroku
   
   # Windows
   # Download from https://devcenter.heroku.com/articles/heroku-cli
   ```

2. **Login to Heroku**
   ```bash
   heroku login
   ```

3. **Create Heroku App**
   ```bash
   heroku create your-agriclip-app-name
   ```

4. **Deploy**
   ```bash
   git add .
   git commit -m "Deploy to Heroku"
   git push heroku main
   ```

5. **Open the App**
   ```bash
   heroku open
   ```

### Google Cloud Run

1. **Install Google Cloud SDK**
   ```bash
   # Follow instructions at https://cloud.google.com/sdk/docs/install
   ```

2. **Initialize and Authenticate**
   ```bash
   gcloud init
   gcloud auth configure-docker
   ```

3. **Build and Deploy**
   ```bash
   # Build the container
   docker build -t gcr.io/YOUR_PROJECT_ID/agriclip-cnn .
   
   # Push to registry
   docker push gcr.io/YOUR_PROJECT_ID/agriclip-cnn
   
   # Deploy to Cloud Run
   gcloud run deploy agriclip-cnn \
     --image gcr.io/YOUR_PROJECT_ID/agriclip-cnn \
     --platform managed \
     --allow-unauthenticated \
     --region us-central1
   ```

### AWS ECS

1. **Install AWS CLI**
   ```bash
   # Follow instructions at https://aws.amazon.com/cli/
   ```

2. **Configure AWS**
   ```bash
   aws configure
   ```

3. **Create ECR Repository**
   ```bash
   aws ecr create-repository --repository-name agriclip-cnn
   ```

4. **Build and Push**
   ```bash
   # Get login token
   aws ecr get-login-password --region YOUR_REGION | docker login --username AWS --password-stdin YOUR_ACCOUNT.dkr.ecr.YOUR_REGION.amazonaws.com
   
   # Build and tag
   docker build -t agriclip-cnn .
   docker tag agriclip-cnn:latest YOUR_ACCOUNT.dkr.ecr.YOUR_REGION.amazonaws.com/agriclip-cnn:latest
   
   # Push
   docker push YOUR_ACCOUNT.dkr.ecr.YOUR_REGION.amazonaws.com/agriclip-cnn:latest
   ```

5. **Create ECS Cluster and Service**
   - Use AWS Console or CLI to create ECS cluster
   - Create task definition and service

### Azure Container Instances

1. **Install Azure CLI**
   ```bash
   # Follow instructions at https://docs.microsoft.com/en-us/cli/azure/install-azure-cli
   ```

2. **Login to Azure**
   ```bash
   az login
   ```

3. **Create Resources**
   ```bash
   # Create resource group
   az group create --name agriclip-rg --location eastus
   
   # Create container registry
   az acr create --resource-group agriclip-rg --name agriclipregistry --sku Basic
   ```

4. **Build and Deploy**
   ```bash
   # Build and push
   az acr build --registry agriclipregistry --image agriclip-cnn .
   
   # Deploy
   az container create \
     --resource-group agriclip-rg \
     --name agriclip-cnn \
     --image agriclipregistry.azurecr.io/agriclip-cnn \
     --dns-name-label agriclip-cnn \
     --ports 8501
   ```

## 🔧 Configuration

### Environment Variables

- `TF_ENABLE_ONEDNN_OPTS=0`: Disables TensorFlow oneDNN optimizations
- `PYTHONPATH=/app`: Sets Python path for imports
- `PORT`: Port for web server (set by cloud platforms)

### Data Persistence

For Docker deployment, the following directories are mounted as volumes:
- `./data`: PlantVillage and PlantDoc datasets
- `./experiments`: Training results and checkpoints
- `./models`: Trained model files

### Resource Requirements

- **Minimum**: 4GB RAM, 2 CPU cores
- **Recommended**: 8GB RAM, 4 CPU cores
- **GPU**: Optional but recommended for training

## 📊 Monitoring and Logs

### Docker Deployment
```bash
# View logs
docker-compose logs -f

# Check container status
docker-compose ps

# Restart services
docker-compose restart
```

### Local Deployment
```bash
# View Streamlit logs in terminal
# Logs are displayed in the terminal where you ran streamlit run
```

## 🛠️ Troubleshooting

### Common Issues

1. **Port Already in Use**
   ```bash
   # Find process using port 8501
   lsof -i :8501
   
   # Kill process
   kill -9 <PID>
   ```

2. **Docker Build Fails**
   ```bash
   # Clean Docker cache
   docker system prune -a
   
   # Rebuild without cache
   docker-compose build --no-cache
   ```

3. **Memory Issues**
   - Increase Docker memory limit
   - Use smaller batch sizes in training
   - Enable swap space

4. **Import Errors**
   ```bash
   # Check Python path
   echo $PYTHONPATH
   
   # Install missing dependencies
   pip install -r requirements.txt
   ```

### Performance Optimization

1. **Enable GPU Support**
   ```bash
   # Install CUDA-enabled PyTorch
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
   ```

2. **Optimize Docker Images**
   ```bash
   # Use multi-stage builds
   # Minimize layer count
   # Use .dockerignore effectively
   ```

3. **Scale Resources**
   - Increase CPU/memory limits
   - Use load balancers for multiple instances
   - Implement caching strategies

## 🔒 Security Considerations

1. **Environment Variables**
   - Never commit sensitive data to version control
   - Use environment variables for secrets
   - Use `.env` files for local development

2. **Network Security**
   - Use HTTPS in production
   - Implement proper authentication
   - Restrict access to necessary ports

3. **Data Protection**
   - Encrypt sensitive data
   - Implement proper backup strategies
   - Follow data privacy regulations

## 📈 Scaling

### Horizontal Scaling
- Use load balancers
- Deploy multiple instances
- Implement session management

### Vertical Scaling
- Increase resource limits
- Optimize model performance
- Use more powerful hardware

## 🔄 CI/CD Integration

### GitHub Actions Example
```yaml
name: Deploy to Cloud
on:
  push:
    branches: [main]

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Deploy to Cloud
        run: |
          # Your deployment commands here
```

## 📞 Support

For deployment issues:
1. Check the troubleshooting section
2. Review logs for error messages
3. Verify system requirements
4. Contact support with detailed error information

## 📝 License

This deployment guide is part of the AgriCLIP-CNN project. Please refer to the main project license for usage terms.
