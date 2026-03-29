package travelAgent.service.impl;

import org.springframework.ai.document.Document;
import org.springframework.ai.reader.tika.TikaDocumentReader;
import org.springframework.ai.transformer.splitter.TokenTextSplitter;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;
import travelAgent.service.FileService;

import java.util.List;

@Service
public class FileServiceImpl implements FileService {

    @Autowired
    private VectorStore vectorStore;

    @Override
    public void upload (MultipartFile file, String city, String category){
        TikaDocumentReader tikaDocumentReader = new TikaDocumentReader(file.getResource());
        List<Document> documents = tikaDocumentReader.read();

        List<Document> chunks = new TokenTextSplitter().transform(documents);
        chunks.forEach(doc ->{
            doc.getMetadata().put("city", city);
            doc.getMetadata().put("category", category);
            doc.getMetadata().put("source", file.getOriginalFilename());
        });

        vectorStore.add(chunks);
    }

}
