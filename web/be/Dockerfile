FROM node:22-alpine

WORKDIR /app

COPY package.json package-lock.json ./
RUN npm install
COPY . .
EXPOSE 5050

# Lệnh chạy dev (nhớ cài nodemon hoặc ts-node-dev trong package.json)
CMD ["npm", "run", "dev"]