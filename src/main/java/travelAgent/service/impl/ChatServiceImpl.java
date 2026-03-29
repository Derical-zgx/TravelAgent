package travelAgent.service.impl;

import com.fasterxml.jackson.databind.ObjectMapper;
import jakarta.annotation.Resource;
import lombok.extern.slf4j.Slf4j;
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
import travelAgent.vo.QueryAnalysis;

@Slf4j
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

    private final ObjectMapper objectMapper = new ObjectMapper();

    public QueryAnalysis analyze(String input){
        String raw = preClient.prompt()
                .system("""
                            你是一个旅游助手的请求分析器，任务是从用户输入中提取两个字段并输出 JSON。
                            
                            【意图分类规则】
                            - KNOWLEDGE：用户在咨询旅游知识，包括：景点介绍、门票价格、开放时间、
                                         攻略推荐、美食推荐、住宿推荐、气候、文化习俗等。
                                         例："西湖有什么好玩的" / "故宫怎么买票" / "成都有什么好吃的"
                            
                            - TICKET：用户需要查询或购买交通票务，包括：高铁、动车、火车、机票的
                                      班次、余票、价格、时刻表等。
                                      例："北京到上海明天有高铁吗" / "查一下广州到深圳的车票"
                            
                            - NAVIGATION：用户需要导航、查路线、查距离或搜索周边设施。
                                          例："从酒店去故宫怎么走" / "西湖附近有哪些停车场"
                            
                            - PLANNING：用户要规划一段完整的出行行程，通常包含天数或多个目的地。
                                        例："帮我规划三天杭州行程" / "五一假期去云南玩一周怎么安排"
                            
                            【城市提取规则】
                            - 提取用户明确提及的中国城市名（如北京、上海、杭州）
                            - 只取最主要的一个出发/目的地城市
                            - 未提及任何城市则输出 null
                            
                            【输出格式】
                            只输出一行 JSON，不要任何解释、不要 markdown、不要换行：
                            {"intent":"KNOWLEDGE","city":"杭州"}
                        """)
                .user(input)
                .call()
                .content();
        try {
            // 剥掉 DeepSeek R1 的思维链 <think>...</think>
            String json = raw.replaceAll("(?s)<think>.*?</think>", "").trim();
            // 再剥掉可能的 markdown 代码块
            json = json.replaceAll("```json", "").replaceAll("```", "").trim();
            return objectMapper.readValue(json, QueryAnalysis.class);
        } catch (Exception e) {
            // 解析失败时兜底，走知识问答分支
            return new QueryAnalysis(QueryAnalysis.TravelIntent.KNOWLEDGE, null);
        }
    }

    public Flux<String> chat(String input){

        // Step 1：DeepSeek 分析
        QueryAnalysis analysis = analyze(input);
        log.info("QueryAnalysis result: {}", analysis);

        // Step 2：路由，把 input 和 city 交给对应的执行分支
        return switch (analysis.intent()) {
            case KNOWLEDGE, PLANNING -> ragChat(input, analysis.city());
            case TICKET, NAVIGATION  -> directChat(input);
        };
    }

    public Flux<String> ragChat(String input, String city){
        VectorStoreDocumentRetriever.Builder retrieverBuilder = VectorStoreDocumentRetriever
                .builder()
                .vectorStore(vectorStore)
                .topK(5);
        // 有城市才加过滤，没有就全库搜搜
        if (city != null && !city.isBlank()){
            //管理端上传文档时标记metadata，检索时按城市过滤提升精度
            FilterExpressionBuilder builder = new FilterExpressionBuilder();
            Filter.Expression expression = builder.eq("city", city).build();
            retrieverBuilder.filterExpression(expression);
        }

        return chatClient.prompt()
                .user(input)
                .advisors(
                        RetrievalAugmentationAdvisor.builder()
                                .documentRetriever(
                                        retrieverBuilder.build()
                                )
                                .build()
                )
                .stream()
                .content();
    }

    public Flux<String> directChat(String input){
        return chatClient.prompt()
                .user(input)
                .stream()
                .content();
    }

}
