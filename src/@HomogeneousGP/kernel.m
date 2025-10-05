function K = kernel(obj)
    % return kernel from its factorisation
    K = pagemtimes(obj.kernelFactor, 'none', obj.kernelFactor, 'ctranspose'); % 3,3,n1,n2,n3'