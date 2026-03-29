package travelAgent.vo;

import lombok.Data;

@Data
public class Result<T> {

    private String message;
    private Integer messageCode;

    public static <T> Result<T> success(){
        Result<T> result = new Result<>();
        result.messageCode = 1;
        return result;
    }

    public static <T> Result<T> success(String msg){
        Result<T> result = new Result<>();
        result.messageCode = 1;
        result.message = msg;
        return result;
    }

    public static <T> Result<T> error(String msg){
        Result<T> result = new Result<>();
        result.messageCode = 0;
        result.message = msg;
        return result;
    }
}
