function [K, K_noise] = inputKernel(obj, pos, options)
    % compute covariance kernel of input at given positions
    %
    % Input:
    %   pos         (3,P)   double  input positions
    % Optional inputs:
    %   Approximate (1,1)   logical if implemented, use approximate method for computing kernel
    % Output:
    %   K           (3P,3P) double  covariance kernel evaluated at these positions
    arguments
        obj     (1,1)   BaseGP
        pos     (3,:)   double
        options.Approximate (1,1)   logical = false
    end
    P               = size(pos,2);
    input_size      = 3 * P;
    K               = obj.covarianceTensor(pos, pos, 'Matrix', true, 'Approximate', options.Approximate);
    if isscalar(obj.noiseVariance)
        K_noise     = speye(input_size) * obj.noiseVariance;
    else
        K_noise     = diag(sparse(repmat(obj.noiseVariance, P, 1)));
    end
    K               = K + K_noise;
end