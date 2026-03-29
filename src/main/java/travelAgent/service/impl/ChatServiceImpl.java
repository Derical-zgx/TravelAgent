package travelAgent.service.impl;

import jakarta.annotation.Resource;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.rag.advisor.RetrievalAugmentationAdvisor;
import org.springframework.ai.rag.retrieval.search.VectorStoreDocumentRetriever;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.ai.vectorstore.filter.Filter;
import org.springframework.ai.vectorstore.filter.FilterExpressionBuilder;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.stereotype.Service;
import reactor.core.publisher.Flux;

@Service
public class ChatServiceImpl {

    @Autowired
    private VectorStore vectorStore;

    @Resource
    @Qualifier("openAiChatClient")
    private ChatClient chatClient;

    @Resource
    @Qualifier("deepSeekChatClient")
    private ChatClient preClient;


    public Flux<String> chat(String input){

        String city = null;

        //管理端上传文档时标记metadata，检索时按城市过滤提升精度
        FilterExpressionBuilder builder = new FilterExpressionBuilder();
        Filter.Expression expression = builder.eq("city", city).build();

        VectorStoreDocumentRetriever retriever = VectorStoreDocumentRetriever
                .builder()
                .vectorStore(vectorStore)
                .filterExpression(expression)
                .topK(5)
                .build();

        return chatClient.prompt()
                    .advisors(
                            RetrievalAugmentationAdvisor.builder()
                                    .documentRetriever(
                                            retriever
                                    )
                                    .build()
                    )
                    .stream()
                    .content();
    }

}
