package travelAgent.config;

import com.alibaba.cloud.ai.memory.redis.JedisRedisChatMemoryRepository;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.advisor.MessageChatMemoryAdvisor;
import org.springframework.ai.chat.memory.ChatMemory;
import org.springframework.ai.chat.memory.MessageWindowChatMemory;
import org.springframework.ai.ollama.OllamaChatModel;
import org.springframework.ai.openai.OpenAiChatModel;
import org.springframework.ai.tool.ToolCallbackProvider;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.core.io.Resource;

@Configuration
public class ClientConfig {

    @Bean
    public ChatMemory redisChatMemory(){
        return MessageWindowChatMemory.builder()
                .chatMemoryRepository(
                        JedisRedisChatMemoryRepository.builder()
                                .host("localhost")
                                .port(6379)
                                .database(1)
                                .build())
                .build();
    }

    @Value("classpath:prompts/system.st")
    private Resource systemPromptResource;

    @Bean
    public ChatClient openAiChatClient(OpenAiChatModel chatModel,
                                       ChatMemory redisChatMemory,
                                       ToolCallbackProvider toolCallbackProvider){
        return ChatClient.builder(chatModel)
                .defaultSystem(systemPromptResource)
                .defaultAdvisors(MessageChatMemoryAdvisor.builder(redisChatMemory).build())
                .defaultToolCallbacks(toolCallbackProvider.getToolCallbacks())
                .build();
    }

    @Bean
    public ChatClient deepSeekChatClient(OllamaChatModel chatModel){
        return ChatClient.builder(chatModel)
                .build();
    }
}
